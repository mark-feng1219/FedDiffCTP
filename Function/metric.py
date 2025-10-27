import torch

def unscaled_metrics(y_pred, y, scaler, name):
    y = scaler.inverse_transform(y.detach().cpu())
    y_pred = scaler.inverse_transform(y_pred.detach().cpu())
    mse = ((y_pred - y) ** 2).mean()           # MSE
    rmse = torch.sqrt(mse)                     # RMSE
    mae = torch.abs(y_pred - y).mean()         # MAE
    mape = torch.abs((y_pred - y) / y).mean()  # MAPE
    return {
        '{}/mse'.format(name): mse.item(),
        '{}/rmse'.format(name): rmse.item(),
        '{}/mae'.format(name): mae.item(),
        '{}/mape'.format(name): mape.item()
    }
