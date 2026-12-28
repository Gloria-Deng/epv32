"""Train diverse trucks with accuracy-gated replay and L2-SP regularization."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from diagnose_cifar_transfer import table
from eval_cifar_flip import CLASSES
from train_cifar_multiview import quantize, read_bundle
from train_cifar_quadrants import QuadrantNet, export_candidate, int8_scores
from train_truck_sources import load_base, load_vehicle


RETAINED = ("cifar", "cifar102", "stl", "coco", "coco_new", "bdd", "visdrone", "uavdt", "drone")
DIVERSE = ("mio", "traffic")
SOURCES = (*RETAINED, *DIVERSE)
DRAWS = {
    "cifar": 80, "cifar102": 28, "stl": 16, "coco": 16, "coco_new": 20,
    "bdd": 28, "visdrone": 18, "uavdt": 14, "drone": 10,
    "mio": 12, "traffic": 14,
}
WEIGHTS = {
    "cifar": 1.0, "cifar102": 1.0, "stl": 1.0, "coco": 1.0, "coco_new": 1.0,
    "bdd": 1.0, "visdrone": 1.0, "uavdt": 1.0, "drone": 1.0,
    "mio": .25, "traffic": .25,
}
AUDIT_CAPS = {"cifar": 512, "cifar102": 512, "stl": 256, "coco": 256, "coco_new": 256,
              "bdd": 256, "visdrone": 128, "uavdt": 64, "drone": 64}
PROTECTED_CLASSES = tuple(CLASSES.index(name) for name in ("automobile", "cat", "dog"))


def load_npz(path, alternate=None):
    with np.load(path) as stored:
        images = stored["images"]
        labels = stored["labels"]
        second = stored[alternate] if alternate and alternate in stored.files else None
    return images, labels, second


def as_pixels(images):
    array = np.asarray(images)
    if array.shape[1] == 3:
        from train_cifar_transfer import pixels
        return pixels(array, 12)
    from train_cifar_transfer import pixels
    return pixels(array.transpose(0, 3, 1, 2), 12)


def load_diverse(args, training, development):
    for source in DIVERSE:
        train_path = getattr(args, source + "_train")
        dev_path = getattr(args, source + "_dev")
        alternate = "closeups" if source == "mio" else None
        images, labels, second = load_npz(train_path, alternate)
        dev_images, dev_labels, _ = load_npz(dev_path)
        training[source] = (as_pixels(images), torch.from_numpy(labels).long(),
                            as_pixels(second) if second is not None else None)
        development[source] = (as_pixels(dev_images), torch.from_numpy(dev_labels).long())
    return training, development


@torch.inference_mode()
def teacher_views(inputs, alternate, model):
    def one(x):
        raw = torch.from_numpy(int8_scores(x, *model).astype(np.float32))
        flip = torch.from_numpy(int8_scores(x.flip(-1), *model).astype(np.float32))
        return torch.stack((raw, flip), dim=1)
    first = one(inputs)
    second = one(alternate) if alternate is not None else first
    return first, second


def prepare_teachers(training, model):
    return {source: teacher_views(inputs, alternate, model)
            for source, (inputs, _, alternate) in training.items()}


def make_audit(training):
    audit, pools = {}, {}
    for index, source in enumerate(RETAINED):
        inputs, labels, _ = training[source]
        count = min(AUDIT_CAPS[source], len(inputs))
        rng = np.random.default_rng(20261450 + index)
        ids = np.sort(rng.choice(len(inputs), size=count, replace=False))
        mask = np.ones(len(inputs), dtype=bool)
        mask[ids] = False
        audit[source] = (inputs[torch.from_numpy(ids)], labels[torch.from_numpy(ids)])
        pools[source] = torch.from_numpy(np.flatnonzero(mask))
    return audit, pools


@torch.inference_mode()
def audit_metrics(net, audit):
    per_source, class_correct = {}, dict.fromkeys(PROTECTED_CLASSES, 0)
    total = 0
    margin_sum = 0.
    for source, (inputs, labels) in audit.items():
        logits = net(inputs.contiguous(memory_format=torch.channels_last))
        prediction = logits.argmax(dim=1)
        correct = prediction == labels
        true_score = logits.gather(1, labels[:, None]).squeeze(1)
        other_score = logits.scatter(1, labels[:, None], float("-inf")).max(dim=1).values
        margin_sum += float((true_score - other_score).clamp(-10, 10).sum())
        per_source[source] = int(correct.sum())
        total += per_source[source]
        for label in class_correct:
            class_correct[label] += int((correct & (labels == label)).sum())
    return {"total": total, "sources": per_source, "classes": class_correct,
            "score": total + .05 * margin_sum, "margin_sum": margin_sum}


def audit_passes(current, baseline, gate="exact"):
    if gate == "smooth":
        return current["total"] >= baseline["total"] - 2 and current["score"] >= baseline["score"]
    if current["total"] < baseline["total"]:
        return False
    if any(current["sources"][source] < baseline["sources"][source] for source in baseline["sources"]):
        return False
    return all(current["classes"][label] >= baseline["classes"][label] for label in baseline["classes"])


def flatten(tensors):
    return torch.cat([item.reshape(-1) for item in tensors])


def apply_step(parameters, position):
    offset = 0
    for parameter in parameters:
        end = offset + parameter.numel()
        parameter.copy_(position[offset:end].reshape_as(parameter))
        offset = end


def project_step(step, gradients, rounds=12):
    projected = step.double()
    gradients = [gradient.double() for gradient in gradients]
    for _ in range(rounds):
        for gradient in gradients:
            dot = torch.dot(projected, gradient)
            if dot > 0:
                projected -= dot / gradient.dot(gradient).clamp_min(1e-20) * gradient
    deficit = max((float(torch.dot(projected, gradient)) for gradient in gradients), default=0.)
    if deficit > 1e-10:
        return torch.zeros_like(step), True, deficit
    return projected.to(step.dtype), False, deficit


def train(args, training, development, calibration):
    torch.manual_seed(args.seed)
    generators = {name: torch.Generator().manual_seed(args.seed + i + 1) for i, name in enumerate(SOURCES)}
    net = QuadrantNet(args.initial if args.initial.is_file() else args.initial / "model.pt", include_mean=True)
    anchor = torch.load(args.car_anchor / "model.pt", map_location="cpu", weights_only=True)
    with torch.no_grad():
        net.head.weight[1].copy_(anchor["head.weight"][1])
        net.head.bias[1].copy_(anchor["head.bias"][1])
    net.backbone.c1.requires_grad_(False)
    net.backbone.b1.requires_grad_(False)
    net = net.to(memory_format=torch.channels_last)
    car_mask = torch.ones(10)
    car_mask[1] = 0
    net.head.weight.register_hook(lambda gradient: gradient * car_mask[:, None])
    net.head.bias.register_hook(lambda gradient: gradient * car_mask)
    net.train()
    for module in net.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eval()
    car_weight = net.head.weight[1].detach().clone()
    car_bias = net.head.bias[1].detach().clone()
    base_model = read_bundle(args.base)
    teachers = prepare_teachers(training, base_model)
    parameters = [p for p in net.backbone.parameters() if p.requires_grad] + list(net.head.parameters())
    base_parameters = [p.detach().clone() for p in parameters]
    audit, pools = make_audit(training)
    baseline_audit = audit_metrics(net, audit)
    accepted_audit = baseline_audit
    print("baseline_audit", json.dumps(baseline_audit), flush=True)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in net.backbone.parameters() if p.requires_grad], "lr": .00008},
        {"params": net.head.parameters(), "lr": .00020},
    ], weight_decay=.00005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=.00004)
    class_weights = torch.ones(10)
    class_weights[1], class_weights[9] = 1.2, 1.4
    rows = []
    args.out.mkdir(parents=True, exist_ok=True)
    calibration = torch.cat(calibration[:2])
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.
        batches = corrected = fallbacks = accuracy_rejects = 0
        max_deficit = 0.
        for _ in range(args.steps_per_epoch):
            samples, labels, targets, source_tags = [], [], [], []
            for source in SOURCES:
                inputs, target, alternate = training[source]
                count = DRAWS[source]
                if source in (*DIVERSE, "mio"):
                    car_ids = torch.where(target == 1)[0]
                    truck_ids = torch.where(target == 9)[0]
                    half = count // 2
                    ids = torch.cat((
                        car_ids[torch.randint(len(car_ids), (half,), generator=generators[source])],
                        truck_ids[torch.randint(len(truck_ids), (count-half,), generator=generators[source])],
                    ))
                else:
                    pool = pools.get(source)
                    positions = torch.randint(len(pool) if pool is not None else len(inputs),
                                              (count,), generator=generators[source])
                    ids = pool[positions] if pool is not None else positions
                use_alt = alternate is not None and torch.rand((), generator=generators[source]) < (.5 if source == "mio" else .25)
                chosen = alternate[ids] if use_alt else inputs[ids]
                teacher = teachers[source][1 if use_alt else 0][ids]
                samples.append(chosen)
                labels.append(target[ids])
                targets.append(teacher)
                source_tags.extend([source] * count)
            batch = torch.cat(samples)
            target = torch.cat(labels)
            teacher = torch.cat(targets)
            flipped = torch.rand(len(batch), generator=generators["cifar"]) < .5
            batch[flipped] = batch[flipped].flip(-1)
            teacher = teacher[torch.arange(len(batch)), flipped.long()]
            logits = net(batch.contiguous(memory_format=torch.channels_last))
            sizes = [DRAWS[source] for source in SOURCES]
            logit_parts = logits.split(sizes)
            label_parts = target.split(sizes)
            teacher_parts = teacher.split(sizes)
            parts = []
            for source, score, y, expected in zip(SOURCES, logit_parts, label_parts, teacher_parts, strict=True):
                ce = F.cross_entropy(score, y, weight=class_weights)
                kd_weight = 2.0 if source in RETAINED else .25
                kd = F.kl_div(F.log_softmax(score / 2, dim=-1), F.softmax(expected / 2, dim=-1),
                              reduction="batchmean") * 4
                parts.append(ce + kd_weight * kd)
            total = sum(WEIGHTS[source] * part for source, part in zip(SOURCES, parts, strict=True))
            l2 = sum((parameter - base).pow(2).sum() for parameter, base in zip(parameters, base_parameters, strict=True))
            l2 = l2 / sum(parameter.numel() for parameter in parameters)
            total = total + args.l2_weight * l2
            anchors = [flatten(torch.autograd.grad(parts[SOURCES.index(source)], parameters, retain_graph=True))
                       for source in RETAINED]
            before = flatten(parameters).detach()
            previous_optimizer = deepcopy(optimizer.state_dict())
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()
            with torch.no_grad():
                raw = flatten(parameters) - before
                step, fallback, projection_deficit = project_step(raw, anchors)
                if fallback:
                    fallbacks += 1
                elif not torch.equal(step, raw):
                    apply_step(parameters, before + step)
                    corrected += 1
                net.head.weight[1].copy_(car_weight)
                net.head.bias[1].copy_(car_bias)
            current_audit = None if fallback else audit_metrics(net, audit)
            if current_audit is None or not audit_passes(current_audit, baseline_audit, args.gate):
                with torch.no_grad():
                    apply_step(parameters, before)
                optimizer.load_state_dict(previous_optimizer)
                accuracy_rejects += int(not fallback)
            else:
                accepted_audit = current_audit
            with torch.no_grad():
                after = flatten(parameters) - before
                deficit = max(float(torch.dot(after, g) / g.norm().clamp_min(1e-20)) for g in anchors)
                max_deficit = max(max_deficit, deficit, projection_deficit)
            total_loss += float(total.detach())
            batches += 1
        schedule.step()
        row = dict(seed=args.seed, mode=args.mode, epoch=epoch, loss=total_loss / batches,
                   projected_batches=corrected, fallback_batches=fallbacks,
                   accuracy_rejects=accuracy_rejects, audit_total=accepted_audit["total"],
                   audit_score=accepted_audit["score"], gate=args.gate,
                   max_positive_projection=max_deficit)
        rows.append(row)
        print(json.dumps(row), flush=True)
        if epoch in (args.epochs // 2, args.epochs):
            with torch.no_grad():
                net.head.weight[1].copy_(car_weight)
                net.head.bias[1].copy_(car_bias)
            destination = args.out / f"epoch{epoch}"
            destination.mkdir(parents=True, exist_ok=True)
            parameters_int8, head = quantize(net, calibration)
            export_candidate(destination, net, parameters_int8, head,
                             (training["cifar"][0][:24].numpy(), training["cifar"][1][:24].numpy()))
    table(args.out / "training.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "cifar102-train", "cifar102-dev", "stl", "coco-train", "coco-dev",
                 "coco_new-train", "coco_new-dev", "bdd-train", "bdd-dev", "visdrone-train", "visdrone-dev",
                 "uavdt-train", "uavdt-dev", "drone-train", "mio-train", "mio-dev",
                 "traffic-train", "traffic-dev",
                 "base", "initial", "car-anchor", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps-per-epoch", type=int, default=40)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--l2-weight", type=float, default=.5)
    parser.add_argument("--gate", choices=("exact", "smooth"), default="smooth")
    parser.add_argument("--mode", choices=("accuracy",), default="accuracy")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    training, development, calibration = load_base(args)
    training, development, vehicle_calibration = load_vehicle(args, training, development, [])
    training, development = load_diverse(args, training, development)
    del vehicle_calibration
    train(args, training, development, calibration)


if __name__ == "__main__":
    main()
