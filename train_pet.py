import torch
import torchvision as tv
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms as T
from tqdm import tqdm

def main():
    DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
    DATA_ROOT = "./data_pets"
    BATCH = 32
    EPOCHS = 5
    LR = 3e-4

    tf = T.Compose([
        T.Resize((256,256)),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])

    dataset = tv.datasets.OxfordIIITPet(root=DATA_ROOT, split="trainval",
                                        target_types="category", download=True, transform=tf)
    n = len(dataset)
    train_ds, val_ds = random_split(dataset, [int(0.8*n), n-int(0.8*n)])
    # ⚠️ 改成 num_workers=0
    train_ld = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
    val_ld   = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=0)

    model = tv.models.resnet50(weights=tv.models.ResNet50_Weights.IMAGENET1K_V2)
    for name, p in model.named_parameters():
        if not name.startswith("layer4") and not name.startswith("fc"):
            p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, len(dataset.classes))
    model.to(DEVICE)

    opt = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
    crit = nn.CrossEntropyLoss()

    best = 0.0
    for epoch in range(1, EPOCHS+1):
        model.train()
        pbar = tqdm(train_ld, desc=f"Epoch {epoch}/{EPOCHS}")
        total, correct = 0, 0
        for x, y in pbar:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            total += y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            pbar.set_postfix(loss=float(loss), acc=f"{correct/total:.3f}")

        # 验证
        model.eval()
        tot, cor = 0, 0
        with torch.no_grad():
            for x, y in val_ld:
                x, y = x.to(DEVICE), y.to(DEVICE)
                logits = model(x)
                tot += y.size(0)
                cor += (logits.argmax(1) == y).sum().item()
        acc = cor / tot
        print(f"val_acc={acc:.4f}")
        if acc > best:
            best = acc
            torch.save({"model": model.state_dict(), "classes": dataset.classes}, "pet_resnet50.pt")
    print("best_val_acc:", best)


if __name__ == "__main__":
    import torch.multiprocessing as mp
    mp.set_start_method('spawn', force=True)
    main()
