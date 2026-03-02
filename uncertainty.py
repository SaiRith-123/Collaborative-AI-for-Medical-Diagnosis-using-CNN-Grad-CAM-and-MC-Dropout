import torch

def mc_dropout_prediction(model, image, n_samples=20):
    model.train()

    predictions = []

    for _ in range(n_samples):
        output = torch.softmax(model(image), dim=1)
        predictions.append(output.detach())

    predictions = torch.stack(predictions)

    mean_prediction = predictions.mean(dim=0)
    uncertainty = predictions.std(dim=0)

    return mean_prediction, uncertainty