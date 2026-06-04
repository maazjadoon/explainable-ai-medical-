import json
from pathlib import Path

BASE = Path(r"d:\Labs\ANN\Explainable AI pythonnotebooks")
p2   = BASE / "Phase2_XAI_Model_Training(1).ipynb"
nb   = json.loads(p2.read_text(encoding="utf-8"))

# ── New train_one_epoch with tqdm batch progress ──────────────────────────────
NEW_TRAIN_ONE_EPOCH = '''\
def train_one_epoch(model, loader, loss_fn, optimizer, device, epoch, epochs):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    bar = tqdm(loader, desc=f"  Epoch {epoch:>3}/{epochs} [train]",
               leave=False, unit="batch",
               bar_format="{l_bar}{bar:25}{r_bar}")

    for images, labels in bar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss   = loss_fn(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds       = logits.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += images.size(0)

        # live batch stats in the bar
        bar.set_postfix(loss=f"{total_loss/total:.4f}",
                        acc=f"{correct/total:.3f}")

    return total_loss / total, correct / total
'''

# ── New train_model with rich epoch header ─────────────────────────────────────
NEW_TRAIN_MODEL = '''\
def train_model(model, loaders, loss_fn, optimizer, scheduler,
                task_cfg, device, unfreeze_epoch=5):
    """
    Full training loop with tqdm progress bars, phase A/B unfreeze,
    early stopping, and per-epoch summary table.
    """
    epochs    = task_cfg["epochs"]
    patience  = task_cfg["patience"]
    ckpt_path = task_cfg["ckpt_path"]

    stopper = EarlyStopping(patience=patience, ckpt_path=ckpt_path)
    history = {"train_loss": [], "val_loss": [],
               "train_acc":  [], "val_acc":  [], "lr": []}

    # Phase A: freeze backbone
    model.freeze_backbone()

    # Header
    print(f"\\n{'='*72}")
    print(f"  {'EPOCH':>5}  {'TRAIN LOSS':>10}  {'TRAIN ACC':>9}  "
          f"{'VAL LOSS':>9}  {'VAL ACC':>8}  {'LR':>10}  {'TIME':>6}  NOTE")
    print(f"{'='*72}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        # Switch to Phase B
        if epoch == unfreeze_epoch + 1:
            print(f"\\n--- Phase B: unfreezing last 2 blocks (epoch {epoch}) ---")
            model.unfreeze_last_blocks(n_blocks=2)
            optimizer = optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=task_cfg["lr"] * 0.1,
                weight_decay=task_cfg["weight_decay"]
            )

        tr_loss, tr_acc          = train_one_epoch(model, loaders["train"],
                                                   loss_fn, optimizer, device,
                                                   epoch, epochs)
        vl_loss, vl_acc, _, _, _ = evaluate(model, loaders["val"], loss_fn, device)
        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)
        history["lr"].append(current_lr)

        elapsed = time.time() - t0

        # Best marker
        is_best  = vl_loss < stopper.best_loss
        note     = "*** BEST ***" if is_best else ""
        phase    = "A" if epoch <= unfreeze_epoch else "B"

        print(f"  {epoch:>5}  {tr_loss:>10.4f}  {tr_acc:>9.4f}  "
              f"{vl_loss:>9.4f}  {vl_acc:>8.4f}  {current_lr:>10.2e}"
              f"  {elapsed:>5.1f}s  {note}")

        if stopper.step(vl_loss, model):
            print(f"\\nEarly stopping at epoch {epoch} "
                  f"(no improvement for {patience} epochs)")
            break

    print(f"{'='*72}")
    print(f"  Best val loss : {stopper.best_loss:.4f}")
    print(f"  Best val acc  : {max(history['val_acc']):.4f}")
    stopper.restore_best(model)
    return history


print("Training utilities defined ✅")
print("\\nTo train brain tumor model, run:")
print("  brain_history = train_model(brain_model, brain_loaders, brain_loss_fn,")
print("                              brain_opt, brain_sched, CFG[\'brain_tumor\'], DEVICE)")
'''

# ── Patch the notebook ─────────────────────────────────────────────────────────
OLD_TRAIN_ONE = "def train_one_epoch(model, loader, loss_fn, optimizer, device):"
OLD_TRAIN_MOD = "def train_model(model, loaders, loss_fn, optimizer, scheduler,"

patched = 0
for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])

    # Cell with both functions
    if OLD_TRAIN_ONE in src and OLD_TRAIN_MOD in src:
        # Add tqdm import at top if missing
        if "from tqdm" not in src:
            src = "from tqdm.auto import tqdm\n\n" + src

        # Replace train_one_epoch
        import re
        # Find and replace train_one_epoch block (up to train_model def)
        src = re.sub(
            r"def train_one_epoch\(.*?\)(?=\ndef train_model)",
            NEW_TRAIN_ONE.rstrip(),
            src,
            flags=re.DOTALL
        )
        # Replace train_model block (up to print statements at end)
        src = re.sub(
            r"def train_model\(.*",
            NEW_TRAIN_MODEL,
            src,
            flags=re.DOTALL
        )

        lines = [l + "\n" for l in src.splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        cell["source"] = lines
        patched += 1
        print(f"Patched training functions cell")

if patched == 0:
    print("ERROR: Could not find training functions cell!")
else:
    p2.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Saved Phase2 notebook with tqdm progress bars")
