import matplotlib.pyplot as plt

train_acc_pct = [t.item() / len(train_data) * 100 for t in train_corr]
test_acc_pct  = [t.item() / len(test_data)  * 100 for t in test_corr]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(train_loss, label='Train loss', color='#534AB7', marker='o', linewidth=2)
ax1.plot(test_loss,  label='Test loss',  color='#1D9E75', marker='s', linewidth=2, linestyle='--')
ax1.set_title('Loss per epoch')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(train_acc_pct, label='Train accuracy', color='#534AB7', marker='o', linewidth=2)
ax2.plot(test_acc_pct,  label='Test accuracy',  color='#1D9E75', marker='s', linewidth=2, linestyle='--')
ax2.set_title('Accuracy per epoch')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.set_ylim([0, 100])
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.suptitle('ResNet18 — Dog vs Cat Training', fontsize=13)
plt.tight_layout()
plt.savefig('assets/training_curves.png', dpi=150)
plt.show()