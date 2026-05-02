import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-4,
    weight_decay=0.01
)

epochs     = 10
train_corr = []
train_loss = []
test_corr  = []
test_loss  = []

for i in range(epochs):
    trn_corr = 0
    tes_corr = 0

    # Phase 2: unfreeze layer4 exactly at epoch 5
    if i == 5:
        for param in model.layer4.parameters():
            param.requires_grad = True
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=1e-5,
            weight_decay=0.01
        )

    # Training
    model.train()
    for b, (X_train, y_train) in enumerate(train_data_load):
        b += 1
        X_train, y_train = X_train.to(device), y_train.to(device)

        y_predict = model(X_train)
        losses    = criterion(y_predict, y_train)

        predicted = torch.max(y_predict, 1)[1]
        trn_corr += (predicted == y_train).sum()

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        if b % 200 == 0:
            print(f'Epoch {i}  Batch {b}  Loss {losses.item():.4f}')

    train_corr.append(trn_corr)
    train_loss.append(losses.item())

    # Evaluation
    model.eval()
    total_test_loss = 0.0
    with torch.no_grad():
        for b, (X_test, y_test) in enumerate(test_data_load):
            X_test, y_test = X_test.to(device), y_test.to(device)
            y_pid      = model(X_test)
            losses1    = criterion(y_pid, y_test)
            predicted1 = torch.max(y_pid, 1)[1]
            tes_corr  += (predicted1 == y_test).sum()
            total_test_loss += losses1.item()

    test_corr.append(tes_corr)
    test_loss.append(total_test_loss / len(test_data_load))

    trn_acc = trn_corr.item() / len(train_data) * 100
    tst_acc = tes_corr.item() / len(test_data)  * 100
    print(f'Epoch {i} | Train: {trn_acc:.2f}% | Test: {tst_acc:.2f}%')

torch.save(model.state_dict(), "models/resnet18.pth")