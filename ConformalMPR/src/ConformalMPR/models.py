# --------------------------------ConformalMPR: models.py-------------------------------- #
# Author: Miriam Simm                                                                     #
# Email: miriam.simm@kit.edu                                                              #
# Description: Model classes for quantile regression (CQR) and standard regression (SCP). #
# --------------------------------------------------------------------------------------- #

import copy
from datetime import datetime
import os
import time
import joblib
import matplotlib.pyplot as plt
import numpy as np
from cmcrameri import cm
from quantile_forest import RandomForestQuantileRegressor
import torch
from xgboost import XGBRegressor
from ConformalMPR.losses import quantile_loss
from ConformalMPR.utils import calibrate_cqr, compute_PICP_NMPIW, prediction_intervals_cqr

plt.rcParams['ytick.major.pad'] = 10
plt.rcParams['xtick.major.pad'] = 10
plt.rc('text', usetex=True)
plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
    "font.family": "sans-serif",
    "font.size": 15
})
cm_colors = cm.batlow(np.linspace(0, 1, 10))


class QNN(torch.nn.Module):
    def __init__(self, num_nodes, num_layers, num_variables, num_outputs):
        super().__init__()
        layers = []
        layers.append(torch.nn.Linear(num_variables, num_nodes))
        layers.append(torch.nn.ReLU())
        for _ in range(num_layers-1):
            layers.append(torch.nn.Linear(num_nodes, num_nodes))
            layers.append(torch.nn.ReLU())
        layers.append(torch.nn.Linear(num_nodes, num_outputs))
        self.model = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class QuantileNN:
    def __init__(
        self, args, num_variables, num_nodes=256, num_layers=3, num_outputs=2, learning_rate=0.001, weight_decay=1e-6,
        batch_size=256, loss_function=quantile_loss, device="cpu", quantiles=[0.05, 0.95], model_task=None,
        process_rate=None, model_path=None
    ):
        self.process_rate = args.process_rate if process_rate is None else process_rate
        self.model_path = args.model_path if model_path is None else model_path
        self.transform = args.transform
        self.num_variables = num_variables
        self.num_nodes = num_nodes
        self.num_layers = num_layers
        self.num_outputs = num_outputs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.loss_function = loss_function
        self.device = device

        self.train_losses = []
        self.val_losses = []
        self.full_losses = []
        self.coverages = []
        self.average_lengths = []

        self.model = self.build().to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.75, patience=10, min_lr=1e-6
        )
        self.quantiles = quantiles

    def build(self):
        return QNN(
            num_nodes=self.num_nodes,
            num_layers=self.num_layers,
            num_variables=self.num_variables,
            num_outputs=self.num_outputs,
        )

    def fit(self, X_train, y_train, X_val, y_val):
        model = copy.deepcopy(self.model)
        model = model.to(self.device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.75, patience=10, min_lr=1e-6
        )
        train_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(
                torch.tensor(X_train, dtype=torch.float32, device=self.device),
                torch.tensor(y_train, dtype=torch.float32, device=self.device)
            ),
            batch_size=self.batch_size,
            shuffle=True,
        )
        X_val = torch.tensor(X_val, dtype=torch.float32, device=self.device)
        y_val = torch.tensor(y_val, dtype=torch.float32, device=self.device)

        best_coverage = 0.0
        best_epoch = 0
        best_count = float('inf')
        best_average_length = float('inf')
        start_epoch = 0

        checkpoint_path = f"{self.model_path}/checkpoints"
        checkpoint_file = f"{checkpoint_path}/qnn_checkpoint_{self.process_rate}.pt"
        if not os.path.exists(checkpoint_path):
            os.makedirs(checkpoint_path)
        if os.path.exists(checkpoint_file):
            checkpoint = torch.load(checkpoint_file, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            self.train_losses = checkpoint['train_losses']
            self.val_losses = checkpoint['val_losses']
            self.coverages = checkpoint['coverages']
            self.average_lengths = checkpoint['average_lengths']
            best_average_length = checkpoint['best_average_length']
            best_coverage = checkpoint['best_coverage']
            best_epoch = checkpoint['best_epoch']
            best_count = checkpoint['best_count']
            print(f"Resumed training from epoch {start_epoch}.")

        # Cross-validation training loop
        max_epochs = 150
        count = 0
        print(self.quantiles)
        for epoch in range(start_epoch, max_epochs):
            t0 = time.time()
            model.train()
            train_loss = 0.0
            for batch_features, batch_labels in train_loader:
                optimizer.zero_grad()
                predictions = model(batch_features)
                loss_value = quantile_loss(predictions, batch_labels, self.quantiles)
                loss_value.backward()
                optimizer.step()
                train_loss += loss_value.cpu().item() * batch_features.size(0)
                count += 1
            train_loss /= len(train_loader.dataset)
            self.train_losses.append(train_loss)

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                predictions = model(X_val)
                loss_value = quantile_loss(predictions, y_val, self.quantiles)
                val_loss = loss_value.item()
            self.val_losses.append(val_loss)

            predictions = predictions.cpu().numpy()
            coverage, average_length = compute_PICP_NMPIW(
                np.exp(y_val.cpu().numpy()), np.exp(predictions[:, 0]), np.exp(predictions[:, 1]), train=True)
            self.coverages.append(coverage)
            self.average_lengths.append(average_length)

            torch.cuda.synchronize() if torch.cuda.is_available() else None
            t1 = time.time()
            tdiff = t1-t0
            print(
                f"CV: Epoch {epoch+1}, elapsed time: {tdiff:.2f}s, train loss: {train_loss:.4f}, val loss: {val_loss:.4f}, coverage: {coverage:.4f}, avg length: {average_length:.4f}"
            )

            if (coverage >= 90) and (average_length < best_average_length):
                best_average_length = average_length
                best_coverage = coverage
                best_epoch = epoch
                best_count = count
                print(
                    f"New best model found at epoch {epoch+1} and count {count} with coverage: {coverage:.4f} and avg length: {average_length:.4f}"
                )

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_losses': self.train_losses,
                'val_losses': self.val_losses,
                'coverages': self.coverages,
                'average_lengths': self.average_lengths,
                'best_average_length': best_average_length,
                'best_coverage': best_coverage,
                'best_epoch': best_epoch,
                'best_count': best_count,
            }, checkpoint_file)

            scheduler.step(val_loss)

        # Full training loop
        print(f"Retraining on full training + validation data with best epoch {best_epoch} and best count {best_count}")

        X = np.vstack((X_train, X_val.cpu().numpy()))
        y = np.concatenate((y_train, y_val.cpu().numpy()), axis=0)

        full_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(
                torch.tensor(X, dtype=torch.float32, device=self.device),
                torch.tensor(y, dtype=torch.float32, device=self.device)
            ),
            batch_size=self.batch_size,
            shuffle=False,
        )

        count = 0
        for epoch in range(best_epoch+1):
            if count >= best_count:
                break
            t0 = time.time()
            self.model.train()
            epoch_loss = 0.0
            for batch_features, batch_labels in full_loader:
                count += 1
                self.optimizer.zero_grad()
                predictions = self.model(batch_features)
                loss_value = quantile_loss(predictions, batch_labels, self.quantiles)
                loss_value.backward()
                self.optimizer.step()
                epoch_loss += loss_value.cpu().item() * batch_features.size(0)

                if count >= best_count:
                    break
            epoch_loss = epoch_loss / len(full_loader.dataset)
            self.full_losses.append(epoch_loss)

            torch.cuda.synchronize() if torch.cuda.is_available() else None
            t1 = time.time()
            tdiff = t1-t0
            print(f"Full: Epoch {epoch+1}, elapsed time: {tdiff:.2f}s, loss: {epoch_loss:.4f}")
            self.scheduler.step(epoch_loss)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if not os.path.exists(f"{self.model_path}/model_metadata"):
            os.makedirs(f"{self.model_path}/model_metadata")
        with open(f"{self.model_path}/model_metadata/qnn_{self.process_rate}_metadata_{timestamp}.txt", "w") as f:
            f.write(f"Date and time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Process rate: {self.process_rate}\n")
            f.write(f"Number of input features: {X_train.shape[1]}\n")
            f.write(f"Training samples: {X_train.shape[0]}\n")
            f.write(f"Validation samples: {X_val.shape[0]}\n")
            f.write(f"Batch size: {full_loader.batch_size}\n")
            f.write(f"Max epochs: {max_epochs}\n")
            f.write(f"Final epoch: {epoch+1}\n")
            f.write(f"Final count: {count}\n")
            f.write(f"Best epoch: {best_epoch+1}\n")
            f.write(f"Best count: {best_count}\n")
            f.write(f"Final loss: {self.full_losses[-1]:.4f}\n")
        np.savez(
            f"{self.model_path}/model_metadata/qnn_{self.process_rate}_training_history.npz",
            train_losses=np.array(self.train_losses),
            val_losses=np.array(self.val_losses),
            full_losses=np.array(self.full_losses),
            coverages=np.array(self.coverages),
            avg_lengths=np.array(self.average_lengths)
        )
        self.save()
        self.plot_training()

    @torch.no_grad()
    def predict(self, X):
        self.model.eval()
        X = torch.tensor(X, dtype=torch.float32, device=self.device)
        prediction = self.model(X).cpu().numpy()
        if self.transform == "log":
            prediction = np.exp(prediction)
        return prediction[:, 0], prediction[:, 1]

    def save(self):
        torch.save(self.model.state_dict(), f"{self.model_path}/qnn_{self.process_rate}.pt")
        print(f"Model saved to {self.model_path}/qnn_{self.process_rate}.pt")

    def load(self):
        self.model = self.build()
        self.model.load_state_dict(
            torch.load(f"{self.model_path}/qnn_{self.process_rate}.pt", weights_only=True, map_location=self.device)
        )
        self.model.to(self.device)

    def calibrate(self, X_calib, y_calib):
        predicted_lower_quantile, predicted_upper_quantile = self.predict(X_calib)
        y_calib = np.exp(y_calib) if self.transform == "log" else y_calib
        q_hat = calibrate_cqr(predicted_lower_quantile, predicted_upper_quantile, y_calib)
        return q_hat

    def predict_intervals(self, X):
        q_hat = np.loadtxt(f"{self.model_path}/conformal_quantiles/{self.process_rate}_qnn.txt")
        predicted_lower_quantile, predicted_upper_quantile = self.predict(X)
        lower, upper = prediction_intervals_cqr(
            predicted_lower_quantile, predicted_upper_quantile, q_hat
        )
        lower_rounded, upper_rounded = prediction_intervals_cqr(
            predicted_lower_quantile, predicted_upper_quantile, q_hat, rounded=True
        )
        return lower, upper, lower_rounded, upper_rounded

    def plot_training(self, args=None):
        plot_dir = f"{self.model_path}/plots"
        if not os.path.exists(plot_dir):
            os.makedirs(plot_dir)

        if args is not None:
            data_file = f"{args.model_path}/model_metadata/qnn_{self.process_rate}_training_history.npz"
            data = np.load(data_file, allow_pickle=True)
            train_losses = data['train_losses']
            val_losses = data['val_losses']
            full_losses = data['full_losses']
            coverages = data['coverages']
            average_lengths = data['avg_lengths']
            process_rate = args.process_rate
        else:
            coverages = self.coverages
            average_lengths = self.average_lengths
            train_losses = self.train_losses
            val_losses = self.val_losses
            full_losses = self.full_losses
            process_rate = self.process_rate

        fig_width = 18/2.54
        fig_height = 1.5*fig_width*2/(1+np.sqrt(5))

        plt.figure(figsize=(fig_width, fig_height))
        plt.plot(coverages, "--", color=cm_colors[0])
        plt.xlabel("Epochs")
        plt.ylabel("Coverage")
        plt.savefig(f"{plot_dir}/nn_training_coverage_{process_rate}.pdf", bbox_inches="tight")
        plt.clf()
        plt.close()

        plt.figure(figsize=(fig_width, fig_height))
        plt.plot(average_lengths, "--", color=cm_colors[0])
        plt.xlabel("Epochs")
        plt.ylabel("Average Length")
        plt.savefig(f"{plot_dir}/nn_training_average_length_{process_rate}.pdf", bbox_inches="tight")
        plt.clf()
        plt.close()

        plt.figure(figsize=(fig_width, fig_height))
        plt.plot(train_losses, "--", label="Train Loss", color=cm_colors[0])
        plt.plot(val_losses, "--", label="Validation Loss", color=cm_colors[2])
        plt.plot(full_losses, "--", label="Full Loss", color=cm_colors[4])
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.legend()
        plt.savefig(f"{plot_dir}/nn_training_loss_{process_rate}.pdf", bbox_inches="tight")
        plt.clf()
        plt.close()


class QuantileRF:
    def __init__(
        self, args, n_estimators=300, max_depth=70, min_samples_split=2, min_samples_leaf=2, max_features=1.0,
        max_samples=0.75, quantiles=[0.05, 0.95], process_rate=None, model_path=None
    ):
        self.process_rate = args.process_rate if process_rate is None else process_rate
        self.model_path = args.model_path if model_path is None else model_path
        self.transform = args.transform
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_samples = max_samples
        self.random_state = args.seed
        self.quantiles = quantiles
        self.model = self.build()

    def build(self):
        return RandomForestQuantileRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            max_samples=self.max_samples,
            random_state=self.random_state,
            n_jobs=144,
            verbose=2,
            default_quantiles=self.quantiles,
        )

    def fit(self, X, y, X_val, y_val):
        self.model.fit(X, y)
        self.save()

    def predict(self, X):
        prediction = self.model.predict(X)
        if self.transform == "log":
            prediction = np.exp(prediction)
        return prediction[:, 0], prediction[:, 1]

    def save(self):
        joblib.dump(self.model, f"{self.model_path}/qrf_{self.process_rate}", compress=3)

    def load(self):
        self.model = joblib.load(f"{self.model_path}/qrf_{self.process_rate}")

    def calibrate(self, X_calib, y_calib):
        predicted_lower_quantile, predicted_upper_quantile = self.predict(X_calib)
        y_calib = np.exp(y_calib) if self.transform == "log" else y_calib
        q_hat = calibrate_cqr(predicted_lower_quantile, predicted_upper_quantile, y_calib)
        return q_hat

    def predict_intervals(self, X):
        q_hat = np.loadtxt(f"{self.model_path}/conformal_quantiles/{self.process_rate}_qrf.txt")
        predicted_lower_quantile, predicted_upper_quantile = self.predict(X)
        lower, upper = prediction_intervals_cqr(
            predicted_lower_quantile, predicted_upper_quantile, q_hat
        )
        lower_rounded, upper_rounded = prediction_intervals_cqr(
            predicted_lower_quantile, predicted_upper_quantile, q_hat, rounded=True
        )
        return lower, upper, lower_rounded, upper_rounded


class QuantileXGB:
    def __init__(
        self, args, n_estimators=500, max_depth=10, learning_rate=0.02, min_child_weight=2, subsample=1.0, gamma=0.2,
        reg_alpha=0.1, reg_lambda=0.1, colsample_bytree=1.0, early_stopping_rounds=30,
        quantiles=[0.05, 0.95], process_rate=None, model_path=None
    ):
        self.process_rate = args.process_rate if process_rate is None else process_rate
        self.model_path = args.model_path if model_path is None else model_path
        self.transform = args.transform
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.random_state = args.seed
        self.early_stopping_rounds = early_stopping_rounds
        self.quantiles = quantiles
        self.model = self.build()

    def build(self):
        return XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            objective='reg:quantileerror',
            n_jobs=50,
            gamma=self.gamma,
            min_child_weight=self.min_child_weight,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            eval_metric='quantile',
            early_stopping_rounds=self.early_stopping_rounds,
            quantile_alpha=np.array(self.quantiles),
        )

    def fit(self, X_train, y_train, X_val, y_val):
        fit_params = {
            "eval_set": [(X_val, y_val)],
            "verbose": True
        }
        self.model.fit(X_train, y_train, **fit_params)
        self.save()

    def predict(self, X):
        prediction = self.model.predict(X)
        if self.transform == "log":
            prediction = np.exp(prediction)
        return prediction[:, 0], prediction[:, 1]

    def save(self):
        joblib.dump(self.model, f"{self.model_path}/qxgb_{self.process_rate}", compress=3)

    def load(self):
        self.model = joblib.load(f"{self.model_path}/qxgb_{self.process_rate}")

    def calibrate(self, X_calib, y_calib):
        predicted_lower_quantile, predicted_upper_quantile = self.predict(X_calib)
        y_calib = np.exp(y_calib) if self.transform == "log" else y_calib
        q_hat = calibrate_cqr(predicted_lower_quantile, predicted_upper_quantile, y_calib)
        return q_hat

    def predict_intervals(self, X):
        q_hat = np.loadtxt(f"{self.model_path}/conformal_quantiles/{self.process_rate}_qxgb.txt")
        predicted_lower_quantile, predicted_upper_quantile = self.predict(X)
        lower, upper = prediction_intervals_cqr(
            predicted_lower_quantile, predicted_upper_quantile, q_hat
        )
        lower_rounded, upper_rounded = prediction_intervals_cqr(
            predicted_lower_quantile, predicted_upper_quantile, q_hat, rounded=True
        )
        return lower, upper, lower_rounded, upper_rounded
