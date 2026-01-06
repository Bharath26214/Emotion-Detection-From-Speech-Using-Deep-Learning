import torch
from captum.attr import IntegratedGradients

import matplotlib.pyplot as plt

# Model Explainability using Captum IntegratedGradients
def explain_model(model, train_loader):

    num_classes = 6
    samples_per_class = {i: None for i in range(num_classes)}

    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    with torch.no_grad():
        for X_batch, y_batch in train_loader:
            for i in range(len(y_batch)):
                label = y_batch[i].item()

                if samples_per_class[label] is None:
                    samples_per_class[label] = (
                        X_batch[i].unsqueeze(0).to(device),
                        label,
                    )

            if all(v is not None for v in samples_per_class.values()):
                break

    ig = IntegratedGradients(model)

    for cls, (sample_input, label) in samples_per_class.items():
        attributions, delta = ig.attribute(
            sample_input, target=label, return_convergence_delta=True
        )

        attr = attributions.squeeze(0).detach().cpu().numpy()
        
        # Plotting Attributions for each emotion class
        plt.imshow(attr.T, aspect="auto", origin="lower", cmap="hot")
        plt.colorbar()
        plt.title(f"Attribution for class {label}")
        plt.xlabel("Time frames")
        plt.ylabel("Features (ZCR + RMS + MFCCs)")
        plt.show()
