import math, torch
from metrics import masked_l1


def learning_rate(cfg, epoch):
    if epoch < 1:
        raise ValueError("Epochs are one based")
    base = cfg["learning_rate"]
    schedule = cfg["scheduler"]
    if schedule["mode"] == "none":
        return base
    if schedule["mode"] != "warmup_cosine_v1":
        raise ValueError("Unsupported scheduler")
    warm = schedule["warmup_epochs"]
    floor = schedule["min_lr"]
    if epoch <= warm:
        return base * epoch / warm
    t = min(1.0, (epoch - warm) / (cfg["epochs"] - warm))
    return floor + 0.5 * (base - floor) * (1 + math.cos(math.pi * t))


def make_optimizer(model, cfg):
    return torch.optim.AdamW(
        model.parameters(),
        lr=cfg["learning_rate"],
        betas=tuple(cfg["betas"]),
        eps=cfg["eps"],
        weight_decay=cfg["weight_decay"],
    )


def valid_count(gt):
    return int((torch.isfinite(gt) & (gt >= 0.05) & (gt <= 30)).sum())


def optimizer_update(model, optimizer, batches, normalized, forward):
    """Pixel-weight microbatch means so partial GT does not bias accumulation.

    The physical microbatch and BN statistics still differ from a single large
    batch. No claim of BN equivalence is made.
    """
    counts = [valid_count(y) for _, y in batches]
    total = sum(counts)
    if not total or not all(counts):
        raise ValueError("Empty supervision")
    optimizer.zero_grad(set_to_none=True)
    loss_value = 0.0
    device = next(model.parameters()).device
    for (source_x, source_y), n in zip(batches, counts):
        x = source_x.to(device)
        y = source_y.to(device)
        pred = forward(model, x)
        loss = masked_l1(pred, y, normalized)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        weighted = loss * (n / total)
        weighted.backward()
        loss_value += float(weighted.detach())
        del pred, loss, weighted, x, y
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads):
        raise ValueError("Nonfinite or missing gradients")
    grad_sq = sum(float(g.detach().double().square().sum()) for g in grads)
    if not math.isfinite(grad_sq):
        raise ValueError("Nonfinite gradient norm")
    optimizer.step()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite parameters after step")
    return {"loss": loss_value, "gradient_l2": math.sqrt(grad_sq), "valid_pixels": total}


def accumulation_groups(loader, accumulation):
    if accumulation < 1:
        raise ValueError("Invalid accumulation")
    group = []
    for batch in loader:
        group.append(batch)
        if len(group) == accumulation:
            yield group
            group = []
    if group:
        yield group


def train_epoch(model, optimizer, loader, cfg, forward, on_update):
    model.train()
    numerator = pixels = steps = samples = 0
    seen = set()
    for group in accumulation_groups(loader, cfg["grad_accum_steps"]):
        ids = [sid for b in group for sid in b["sample_id"]]
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError("Duplicate training sample in epoch")
        seen.update(ids)
        result = optimizer_update(
            model,
            optimizer,
            [(b["audio"], b["depth_m"]) for b in group],
            cfg["normalized_output"],
            forward,
        )
        numerator += result["loss"] * result["valid_pixels"]
        pixels += result["valid_pixels"]
        steps += 1
        samples += len(ids)
        on_update(result | {"epoch_update": steps, "samples_seen": samples, "sample_ids": ids})
    if samples != len(loader.dataset):
        raise ValueError("Training epoch coverage mismatch")
    return {
        "loss": numerator / pixels,
        "valid_pixels": pixels,
        "samples": samples,
        "optimizer_steps": steps,
    }
