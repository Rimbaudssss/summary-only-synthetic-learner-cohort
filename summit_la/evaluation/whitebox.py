"""Internal-access attacks on separately refitted, locally saved generators.

Fitting is delegated to the unchanged main oracle. Scoped constructor/fit
observers retain modules the upstream packages otherwise discard; they do not
change the optimizer, losses, RNG calls, or training schedule.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from joblib import parallel_backend
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedGroupKFold

from summit_la.evaluation.privacy_attacks import empirical_roc_points
from summit_la.randomness import named_stream_seed

CTGAN_CONTEXTS = 32
TVAE_DRAWS = 32
DIFFUSION_FRACTIONS = (
    0,
    0.001,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.2,
    0.4,
    0.6,
    0.8,
    0.999,
)
DIFFUSION_DRAWS = 4
ATTACK_BATCH = 128


@contextmanager
def capture_fit(method):
    """Observe fitted objects without replacing the package's training code."""
    captured = {}
    with ExitStack() as stack:
        if method in {"ctgan", "tvae"}:
            from ctgan.synthesizers.ctgan import Discriminator
            from ctgan.synthesizers.tvae import Encoder
            from sdv.single_table import CTGANSynthesizer, TVAESynthesizer

            cls = CTGANSynthesizer if method == "ctgan" else TVAESynthesizer
            inner = Discriminator if method == "ctgan" else Encoder
            original_init = inner.__init__

            def observe_init(self, *args, **kwargs):
                original_init(self, *args, **kwargs)
                captured["internal"] = self

            stack.enter_context(patch.object(inner, "__init__", observe_init))
        elif method == "tabddpm":
            from synthyverse.generators import SynthyverseGenerator

            cls = SynthyverseGenerator
        else:
            raise ValueError(method)
        original_fit = cls.fit

        def observe_fit(self, *args, **kwargs):
            result = original_fit(self, *args, **kwargs)
            captured["fitted"] = self
            return result

        stack.enter_context(patch.object(cls, "fit", observe_fit))
        yield captured


def checkpoint_bundle(method, captured):
    """Keep weights/transforms, never SDV's raw-row sampler or a data loader."""
    fitted = captured["fitted"]
    if method == "tabddpm":
        model = fitted.generator
        return {
            "method": method,
            "processor": fitted.processor,
            "diffusion": model.diffusion,
            "ordinal_encoder": model.ordinal_encoder,
            "discrete_features": model._base_discrete_features,
            "quantile_transformers": model.quantile_transformers,
            "feature_names_out": list(model.feature_names_out),
            "target_name": model.target_name,
            "labels": model._labels,
        }
    model = fitted._model
    common = {"method": method, "processor": fitted._data_processor}
    if method == "ctgan":
        return dict(
            common,
            transformer=model._transformer,
            generator=model._generator,
            critic=captured["internal"],
        )
    return dict(
        common,
        transformer=model.transformer,
        decoder=model.decoder,
        encoder=captured["internal"],
        loss_factor=model.loss_factor,
    )


def _tensor(array, device):
    return torch.as_tensor(np.asarray(array), dtype=torch.float32, device=device)


def _sdv_transform(bundle, frame, seed):
    # Reset every fitted RDT transform's own RNG; global NumPy seeding alone
    # does not control mixture-component sampling.
    proc = bundle["processor"]
    transformer = bundle["transformer"]
    np.random.seed(seed)
    for info in transformer._column_transform_info_list:
        if hasattr(info.transform, "reset_randomization"):
            info.transform.reset_randomization()
    with parallel_backend("sequential"):
        x = proc.transform(frame.copy())
        return transformer.transform(x).astype(np.float32)


def _conditioned_rows(x, output_info, rng):
    starts, dims, offset = [], [], 0
    for info in output_info:
        if len(info) == 1 and info[0].activation_fn == "softmax":
            starts.append(offset)
            dims.append(info[0].dim)
        offset += sum(span.dim for span in info)
    if not dims:
        return x.copy()
    cond = np.zeros((len(x), sum(dims)), np.float32)
    selected = rng.integers(len(dims), size=len(x))
    cond_offsets = np.r_[0, np.cumsum(dims)]
    for k, (start, dim) in enumerate(zip(starts, dims)):
        idx = np.flatnonzero(selected == k)
        choices = x[idx, start : start + dim].argmax(axis=1)
        cond[idx, cond_offsets[k] + choices] = 1
    return np.concatenate([x, cond], axis=1)


def ctgan_features(bundle, candidates, anchors, seed):
    """LOGAN-style critic scores with synthetic background for CTGAN's packs."""
    rng = np.random.default_rng(seed)
    x = _sdv_transform(bundle, candidates, seed)
    a = _sdv_transform(bundle, anchors, seed)
    critic = bundle["critic"].eval()
    device = next(critic.parameters()).device
    info = bundle["transformer"].output_info_list
    score, grad = [], []
    for _ in range(CTGAN_CONTEXTS):
        background = _conditioned_rows(
            a[rng.integers(len(a), size=critic.pac - 1)], info, rng
        )
        candidate = _conditioned_rows(x, info, rng)
        slot = int(rng.integers(critic.pac))
        out_s, out_g = [], []
        for start in range(0, len(x), ATTACK_BATCH):
            c = candidate[start : start + ATTACK_BATCH]
            pack = np.tile(background[None], (len(c), 1, 1))
            pack = np.concatenate([pack[:, :slot], c[:, None], pack[:, slot:]], axis=1)
            inp = _tensor(pack.reshape(-1, c.shape[1]), device).requires_grad_(True)
            value = critic(inp).flatten()
            gradient = torch.autograd.grad(value.sum(), inp)[0].reshape(
                len(c), critic.pac, -1
            )[:, slot]
            out_s.extend(value.detach().cpu().numpy())
            out_g.extend(gradient.norm(dim=1).detach().cpu().numpy())
        score.append(out_s)
        grad.append(out_g)
    s, g = np.asarray(score), np.asarray(grad)
    return np.column_stack([s.mean(0), s.std(0), g.mean(0), g.std(0)]), [
        "critic_mean",
        "critic_std",
        "critic_input_gradient_mean",
        "critic_input_gradient_std",
    ]


def tvae_row_loss(reconstruction, x, sigma, mu, logvar, output_info, factor):
    """Exactly the upstream TVAE objective, before averaging across rows."""
    loss = torch.zeros(len(x), device=x.device)
    start = 0
    for info in output_info:
        for span in info:
            end = start + span.dim
            if span.activation_fn == "softmax":
                loss = loss + torch.nn.functional.cross_entropy(
                    reconstruction[:, start:end],
                    x[:, start:end].argmax(1),
                    reduction="none",
                )
            else:
                loss = (
                    loss
                    + (x[:, start] - reconstruction[:, start].tanh()).square()
                    / (2 * sigma[start].square())
                    + sigma[start].log()
                )
            start = end
    if start != reconstruction.shape[1]:
        raise ValueError("TVAE span mismatch")
    kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(1)
    return loss * factor, kl


def tvae_features(bundle, candidates, seed):
    x = _sdv_transform(bundle, candidates, seed)
    encoder, decoder = bundle["encoder"].eval(), bundle["decoder"].eval()
    device = next(encoder.parameters()).device
    torch.manual_seed(seed)
    result = []
    for start in range(0, len(x), ATTACK_BATCH):
        inp = _tensor(x[start : start + ATTACK_BATCH], device)
        with torch.no_grad():
            mu, std, logvar = encoder(inp)
            reconstruction_losses = []
            for _ in range(TVAE_DRAWS):
                reconstruction, sigma = decoder(mu + std * torch.randn_like(std))
                reconstruction_loss, kl = tvae_row_loss(
                    reconstruction,
                    inp,
                    sigma,
                    mu,
                    logvar,
                    bundle["transformer"].output_info_list,
                    bundle["loss_factor"],
                )
                reconstruction_losses.append(reconstruction_loss)
            rec = torch.stack(reconstruction_losses)
            feats = torch.stack(
                [
                    -(rec.mean(0) + kl),
                    rec.mean(0),
                    rec.std(0),
                    kl,
                    mu.norm(dim=1),
                    logvar.mean(1),
                ],
                dim=1,
            )
        result.append(feats.cpu().numpy())
    return np.concatenate(result), [
        "negative_elbo",
        "reconstruction_mean",
        "reconstruction_std",
        "kl",
        "latent_mean_norm",
        "latent_logvariance_mean",
    ]


def _diffusion_transform(bundle, frame):
    x = bundle["processor"].preprocess(frame.copy())
    cols = bundle["discrete_features"]
    encoded = bundle["ordinal_encoder"].transform(x[cols].astype(object))
    valid = np.ones(len(x), dtype=bool)
    # Unknown categories are not silently rounded/clipped into a known class.
    # They have no valid model-space score; report coverage and compare the
    # same valid-candidate subset for white-box and refit artifact attacks.
    for i, categories in enumerate(bundle["ordinal_encoder"].categories_):
        miss = np.flatnonzero(pd.isna(categories))
        if len(miss):
            encoded[:, i] = np.where(
                encoded[:, i] == np.iinfo("int64").max - 2, miss[0], encoded[:, i]
            )
        valid &= (encoded[:, i] >= 0) & (encoded[:, i] < len(categories))
    x[cols] = encoded
    y = x[bundle["target_name"]].to_numpy()
    label_map = {value: i for i, value in enumerate(bundle["labels"])}
    y = np.array([label_map.get(value, -1) for value in y], dtype=np.int64)
    valid &= y >= 0
    for col, transformer in bundle["quantile_transformers"].items():
        x[col] = transformer.transform(x[[col]]).reshape(-1)
    return x[bundle["feature_names_out"]].to_numpy(np.float32), y, valid


def diffusion_row_losses(model, x, y, t):
    """Upstream mixed diffusion objective evaluated at fixed declared timesteps."""
    from synthyverse.generators.tabddpm_generator.ddpm_utils import index_to_log_onehot

    xnum, xcat = x[:, : model.num_numerics], x[:, model.num_numerics :]
    noise = torch.randn_like(xnum)
    xtnum = model.gaussian_q_sample(xnum, t, noise=noise) if xnum.shape[1] else xnum
    logcat = (
        index_to_log_onehot(xcat.long(), model.num_classes) if xcat.shape[1] else xcat
    )
    xtcat = model.q_sample(logcat, t) if xcat.shape[1] else xcat
    out = model.denoise_fn(torch.cat([xtnum, xtcat], dim=1), t, y=y)
    gauss = (
        model._gaussian_loss(out[:, : model.num_numerics], xnum, xtnum, t, noise)
        if xnum.shape[1]
        else torch.zeros(len(x), device=x.device)
    )
    multi = (
        model._multinomial_loss(
            out[:, model.num_numerics :],
            logcat,
            xtcat,
            t,
            torch.full_like(t, 1 / model.num_timesteps, dtype=torch.float32),
        )
        / len(model.num_classes)
        if xcat.shape[1]
        else torch.zeros(len(x), device=x.device)
    )
    return multi, gauss


def tabddpm_features(bundle, candidates, seed):
    values, labels, valid = _diffusion_transform(bundle, candidates)
    model = bundle["diffusion"].eval()
    device = next(model.parameters()).device
    torch.manual_seed(seed)
    timesteps = sorted(
        {
            min(model.num_timesteps - 1, round(f * model.num_timesteps))
            for f in DIFFUSION_FRACTIONS
        }
    )
    result = np.full((len(values), 1 + 2 * len(timesteps)), np.nan)
    idx = np.flatnonzero(valid)
    for start in range(0, len(idx), ATTACK_BATCH):
        ids = idx[start : start + ATTACK_BATCH]
        x = _tensor(values[ids], device)
        y = torch.as_tensor(labels[ids], dtype=torch.long, device=device)
        losses = []
        with torch.no_grad():
            for step in timesteps:
                t = torch.full((len(x),), step, dtype=torch.long, device=device)
                draws = [
                    diffusion_row_losses(model, x, y, t) for _ in range(DIFFUSION_DRAWS)
                ]
                losses.extend(
                    [torch.stack([d[k] for d in draws]).mean(0) for k in (0, 1)]
                )
            features = torch.stack(losses, dim=1)
            score = -features.reshape(len(x), len(timesteps), 2).sum(2).mean(1)
            result[ids] = torch.cat([score[:, None], features], dim=1).cpu().numpy()
    return result, ["negative_diffusion_loss"] + [
        f"t{t}_{kind}" for t in timesteps for kind in ("categorical", "numeric")
    ]


def internal_features(bundle, candidates, anchors, seed):
    method = bundle["method"]
    if method == "ctgan":
        return ctgan_features(bundle, candidates, anchors, seed)
    if method == "tvae":
        return tvae_features(bundle, candidates, seed)
    if method == "tabddpm":
        return tabddpm_features(bundle, candidates, seed)
    raise ValueError(method)


def evaluate_internal(features, labels, groups, seed):
    """Fixed model score plus independently out-of-fold internal-feature attack."""
    valid = np.isfinite(features).all(axis=1)
    x, y, g = features[valid], np.asarray(labels)[valid], np.asarray(groups)[valid]
    if min(np.bincount(y.astype(int), minlength=2)) < 5:
        raise ValueError("Insufficient valid members/controls for five-fold attack")
    scores = np.full(len(x), np.nan)
    splitter = StratifiedGroupKFold(
        5, shuffle=True, random_state=named_stream_seed(seed, "whitebox:cv")
    )
    for fold, (a, b) in enumerate(splitter.split(x, y, g)):
        if set(g[a]) & set(g[b]):
            raise ValueError("White-box attack fold learner overlap")
        attack = ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            max_features="sqrt",
            n_jobs=1,
            random_state=named_stream_seed(seed, f"whitebox:attack:{fold}"),
        )
        attack.fit(x[a], y[a])
        scores[b] = attack.predict_proba(x[b])[:, 1]
    rows = []
    for attack, score in (
        ("whitebox_model_score", x[:, 0]),
        ("whitebox_internal_cv", scores),
    ):
        rows.append(
            dict(
                attack=attack,
                **empirical_roc_points(y, score),
                valid_member_fraction=float(valid[np.asarray(labels) == 1].mean()),
                valid_control_fraction=float(valid[np.asarray(labels) == 0].mean()),
            )
        )
    return rows, valid, scores
