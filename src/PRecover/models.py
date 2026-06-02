# --------------------------------------------PRecover: models.py--------------------------------------------- #
# Author: Miriam Simm                                                                                          #
# Email: miriam.simm@kit.edu                                                                                   #
# Description: ML model classes for NN (PyTorch), RF (scikit-learn), XGB (XGBoost), and a linear BaselineModel #
# Each class has the following methods: build(), fit(), predict(), save(), load()                              #
# Additional methods NN class: save_checkpoint(), load_checkpoint(), plot_training()                           #
# Additional methods RF class: feature_importance()                                                            #
# ------------------------------------------------------------------------------------------------------------ #

import copy
from datetime import datetime
import os
from pathlib import Path
import time
from cmcrameri import cm
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score
import torch
from xgboost import XGBRegressor, XGBClassifier
# import PRecover.models as models  # TODO: remove before publishing
# import sys
# sys.modules["models"] = models  # TODO: what is this? -> remove this

plt.rcParams['ytick.major.pad'] = 10
plt.rcParams['xtick.major.pad'] = 10
plt.rcParams.update(
    {
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
        "font.family": "sans-serif",
        "font.size": 16,
    }
)
cm_colors = cm.batlow(np.linspace(0, 1, 10))


# ---------------Neural Network (NN)--------------- #
class FeedForwardNN(torch.nn.Module):
    def __init__(
        self, num_nodes, num_layers, activation_function, num_variables, num_outputs
    ):
        super().__init__()
        layers = []
        layers.append(torch.nn.Linear(num_variables, num_nodes))
        layers.append(activation_function())
        for _ in range(num_layers - 1):
            layers.append(torch.nn.Linear(num_nodes, num_nodes))
            layers.append(activation_function())
        layers.append(torch.nn.Linear(num_nodes, num_outputs))
        self.model = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class EarlyStopping:
    def __init__(self, patience=10, counter=0.0, delta=0.0):
        self.patience = patience
        self.delta = delta
        self.best_loss = float('inf')
        self.counter = counter
        self.stop_training = False
        self.best_model_state = None

    def __call__(self, val_loss, model):
        if val_loss < self.best_loss - self.delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_model_state = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop_training = True
                print(f"Early stopping triggered after {self.patience} epochs without improvement.")


class NN:
    def __init__(
        self, args,
        num_nodes=256, num_layers=3, learning_rate=0.001, weight_decay=1e-6, batch_size=256, loss="mse",
        activation_function="relu", num_variables=10, device="cpu", model_task=None, process_rate=None
    ):
        self.process_rate = args.process_rate if process_rate is None else process_rate
        self.model_task = args.model_task if model_task is None else model_task
        self.output_path = (
            args.output_path
            if model_task is None
            else f"{Path(args.output_path).parents[1]}/{args.integration_mode}_{args.timestep}"
        )
        self.transform = args.transform
        self.num_nodes = num_nodes
        self.num_layers = num_layers
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.loss = loss
        self.activation_function = activation_function
        self.num_variables = num_variables
        self.num_outputs = args.num_outputs
        self.device = device

        self.train_losses = []
        self.val_losses = []
        self.train_metrics = []
        self.val_metrics = []

        self.model = self.build().to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=5
        )
        self.early_stopping = EarlyStopping(patience=10, delta=0.0)

    def build(self):
        activation_functions = {
            'relu': torch.nn.ReLU,
            'tanh': torch.nn.Tanh,
        }
        if self.activation_function not in activation_functions:
            raise ValueError(f"Unsupported activation function: {self.activation_function}.")
        activation_function = activation_functions[self.activation_function]
        return FeedForwardNN(
            num_nodes=self.num_nodes,
            num_layers=self.num_layers,
            activation_function=activation_function,
            num_variables=self.num_variables,
            num_outputs=self.num_outputs,
        )

    def fit(self, X_train, y_train, X_val, y_val, tuning=False):
        dtype = torch.float32 if self.model_task == 'regression' else torch.long
        train_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(
                torch.tensor(X_train, dtype=torch.float32, device=self.device),
                torch.tensor(y_train, dtype=dtype, device=self.device)
                ),
            batch_size=self.batch_size,
            shuffle=True
        )
        val_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(
                torch.tensor(X_val, dtype=torch.float32, device=self.device),
                torch.tensor(y_val, dtype=dtype, device=self.device)
                ),
            batch_size=self.batch_size,
            shuffle=False
        )

        if self.loss == "cross_entropy":
            criterion = torch.nn.CrossEntropyLoss()
        elif self.loss == "mse":
            criterion = torch.nn.MSELoss()
        elif self.loss == "mae":
            criterion = torch.nn.L1Loss()
        elif self.loss == "huber0.5":
            criterion = torch.nn.HuberLoss(delta=0.5)
        elif self.loss == "huber1.0":
            criterion = torch.nn.HuberLoss(delta=1.0)
        elif self.loss == "huber2.0":
            criterion = torch.nn.HuberLoss(delta=2.0)

        if tuning:
            start_epoch = 0
        else:
            start_epoch = self.load_checkpoint()  # TODO: check if works as intended -> seems to work, but double check

        max_epochs = 150
        for epoch in range(start_epoch, max_epochs):
            t0 = time.time()
            self.model.train()
            train_loss, train_metric = 0.0, 0.0
            for batch_features, batch_labels in train_loader:
                self.optimizer.zero_grad()
                output = self.model(batch_features)
                if self.model_task == 'regression':
                    output = output.squeeze()
                loss = criterion(output, batch_labels)
                loss.backward()
                self.optimizer.step()
                train_loss += loss.cpu().item() * batch_features.size(0)
                if self.model_task == "regression":
                    train_metric += r2_score(
                        batch_labels.detach().cpu().numpy(),
                        output.detach().cpu().numpy(),
                    ) * batch_features.size(0)
                else:
                    train_metric += (torch.argmax(output, dim=1) == batch_labels).float().mean().cpu().item()
            train_loss /= len(train_loader.dataset)
            train_metric /= len(train_loader.dataset)
            self.train_losses.append(train_loss)
            self.train_metrics.append(train_metric)

            self.model.eval()
            val_loss, val_metric = 0.0, 0.0
            with torch.no_grad():
                output = self.model(batch_features)
                if self.model_task == 'regression':
                    output = output.squeeze()
                loss = criterion(output, batch_labels)
                val_loss += loss.cpu().item() * batch_features.size(0)
                if self.model_task == "regression":
                    val_metric += r2_score(
                        batch_labels.detach().cpu().numpy(),
                        output.detach().cpu().numpy(),
                    ) * batch_features.size(0)
                else:
                    val_metric += (torch.argmax(output, dim=1) == batch_labels).float().mean().cpu().item()
            val_loss /= len(val_loader.dataset)
            val_metric /= len(val_loader.dataset)
            self.val_losses.append(val_loss)
            self.val_metrics.append(val_metric)

            torch.cuda.synchronize() if torch.cuda.is_available() else None
            t1 = time.time()
            print(
                f"CV: Epoch {epoch+1}, elapsed time: {t1-t0:.2f}s, "
                f"train loss: {train_loss:.4f}, val loss: {val_loss:.4f}"
            )
            self.early_stopping(val_loss, self.model)

            if not tuning:
                self.save_checkpoint(epoch)
            if self.early_stopping.stop_training:
                break
            self.scheduler.step(val_loss)

        if not tuning:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            metadata_dir = f"{self.output_path}/saved_models/{self.model_task}/model_metadata"

            os.makedirs(metadata_dir, exist_ok=True)
            with open(
                f"{metadata_dir}/nn_{self.process_rate}_metadata_{timestamp}.txt",
                "w"
            ) as f:
                f.write(f"Date and time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Process rate: {self.process_rate}\n")
                f.write(f"Number of input features: {X_train.shape[1]}\n")
                f.write(f"Training samples: {X_train.shape[0]}\n")
                f.write(f"Validation samples: {X_val.shape[0]}\n")
                f.write(f"Batch size: {train_loader.batch_size}\n")
                f.write(f"Max epochs: {max_epochs}\n")
                f.write(f"Final epoch: {epoch+1}\n")
            np.savez(
                f"{metadata_dir}/nn_{self.process_rate}_training_history.npz",
                train_losses=np.array(self.train_losses),
                val_losses=np.array(self.val_losses),
                train_metrics=np.array(self.train_metrics),
                val_metrics=np.array(self.val_metrics)
            )
            self.save()
            self.plot_training()

    @torch.no_grad()
    def predict(self, X):
        self.model.eval()
        X = torch.tensor(X, dtype=torch.float32, device=self.device)
        predicted_values = self.model(X).cpu().numpy()
        if self.model_task == "regression" and self.transform == "log":
            predicted_values = np.exp(predicted_values)
        if self.model_task == "classification":
            predicted_values = np.argmax(predicted_values, axis=1)
        return predicted_values

    def save_checkpoint(self, epoch):
        checkpoint_path = f"{self.output_path}/saved_models/{self.model_task}/checkpoints"
        os.makedirs(checkpoint_path, exist_ok=True)
        checkpoint_file = f"{checkpoint_path}/nn_checkpoint_{self.process_rate}.pt"
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            # TODO: change this when publishing
            'early_stopping': {
                'best_loss': self.early_stopping.best_loss,
                'counter': self.early_stopping.counter,
                'stop_training': self.early_stopping.stop_training,
                'best_model_state': self.early_stopping.best_model_state
            },
            # 'early_stopping': self.early_stopping,  # TODO: remove this when publishing
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_metrics': self.train_metrics,
            'val_metrics': self.val_metrics
        }, checkpoint_file)
        print(f"Checkpoint saved at epoch {epoch+1} to {checkpoint_file}.")

    def load_checkpoint(self):
        checkpoint_path = f"{self.output_path}/saved_models/{self.model_task}/checkpoints"
        checkpoint_file = f"{checkpoint_path}/nn_checkpoint_{self.process_rate}.pt"
        print(f"Checkpoint found at {checkpoint_file}.")
        if os.path.exists(checkpoint_file):
            checkpoint = torch.load(checkpoint_file, weights_only=False)  # TODO: should this be True or False?
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            if isinstance(checkpoint['early_stopping'], dict):
                self.early_stopping.best_loss = checkpoint['early_stopping']['best_loss']
                self.early_stopping.counter = checkpoint['early_stopping']['counter']
                self.early_stopping.stop_training = checkpoint['early_stopping']['stop_training']
                self.early_stopping.best_model_state = checkpoint['early_stopping']['best_model_state']
            else:
                self.early_stopping = checkpoint['early_stopping']  # TODO: remove this when publishing
            start_epoch = checkpoint['epoch'] + 1
            self.train_losses = checkpoint['train_losses']
            self.val_losses = checkpoint['val_losses']
            self.train_metrics = checkpoint['train_metrics']
            self.val_metrics = checkpoint['val_metrics']
            print(f"Resumed training from epoch {start_epoch} at {checkpoint_file}.")
        else:
            print(f"No checkpoint found at {checkpoint_file}.")
            start_epoch = 0
        return start_epoch

    def save(self):
        torch.save(
            self.model.state_dict(),
            f"{self.output_path}/saved_models/{self.model_task}/nn_{self.process_rate}.pt",
        )
        print(
            f"Model saved to {self.output_path}/saved_models/{self.model_task}/nn_{self.process_rate}.pt."
        )

    def load(self):
        self.model = self.build()
        self.model.load_state_dict(
            torch.load(
                f"{self.output_path}/saved_models/{self.model_task}/nn_{self.process_rate}.pt",
                weights_only=True,
                map_location=self.device,
            )
        )
        self.model.to(self.device)

    def plot_training(self, args=None):
        plot_dir = f"{self.output_path}/saved_models/{self.model_task}/plots"
        os.makedirs(plot_dir, exist_ok=True)

        if args is not None:  # TODO: why is this needed? -> needed to load training history when not training, but maybe can be done more elegantly (is this true?)
            data_file = (
                f"{args.output_path}/saved_models/{args.model_task}/model_metadata/"
                f"nn_{self.process_rate}_training_history.npz"
            )
            data = np.load(data_file, allow_pickle=True)
            train_losses = data['train_losses']
            val_losses = data['val_losses']
            train_metrics = data['train_metrics']
            val_metrics = data['val_metrics']
            process_rate = self.process_rate  # TODO: why is this needed?
        else:
            train_losses = self.train_losses
            val_losses = self.val_losses
            train_metrics = self.train_metrics
            val_metrics = self.val_metrics
            process_rate = self.process_rate

        fig_width = 1.5 * 12 / 2.54
        fig_height = 1.5 * fig_width * 2 / (1 + np.sqrt(5))

        plt.figure(figsize=(fig_width, fig_height))
        plt.plot(train_losses, "--", label="Training", color=cm_colors[0])
        plt.plot(val_losses, "--", label="Validation", color=cm_colors[4])
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.legend()
        plt.savefig(
            f"{plot_dir}/nn_training_loss_{process_rate}.pdf", bbox_inches="tight"
        )
        plt.clf()
        plt.close()

        plt.figure(figsize=(fig_width, fig_height))
        plt.plot(train_metrics, "--", label="Training", color=cm_colors[0])
        plt.plot(val_metrics, "--", label="Validation", color=cm_colors[4])
        plt.xlabel("Epochs")
        plt.ylabel("Metric")
        plt.legend()
        plt.savefig(
            f"{plot_dir}/nn_training_metric_{process_rate}.pdf", bbox_inches="tight"
        )
        plt.clf()
        plt.close()

# ---------------Random forest (RF)--------------- #
class RF:
    def __init__(
        self, args,
        n_estimators=300, max_depth=70, min_samples_split=2, min_samples_leaf=2, max_features=1.0, max_samples=0.75,
        n_jobs=144, model_task=None, process_rate=None
    ):
        self.process_rate = args.process_rate if process_rate is None else process_rate
        self.model_task = args.model_task if model_task is None else model_task
        self.output_path = (
            args.output_path
            if model_task is None
            else f"{Path(args.output_path).parents[1]}/{args.integration_mode}_{args.timestep}"
        )
        self.transform = args.transform
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_samples = max_samples
        self.n_jobs = n_jobs
        self.random_state = args.seed
        self.model = self.build()

    def build(self):
        model = (
            RandomForestRegressor
            if self.model_task == "regression"
            else RandomForestClassifier
        )
        return model(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            max_samples=self.max_samples,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbose=2,
        )

    def fit(self, X, y, X_val, y_val, tuning=False):
        self.model.fit(X, y)
        if not tuning:
            self.save()
            self.feature_importance()

    def predict(self, X):
        predicted_values = self.model.predict(X)
        if self.model_task == "regression" and self.transform == "log":
            predicted_values = np.exp(predicted_values)
        if self.model_task == "classification" and predicted_values.ndim > 1:
            predicted_values = np.argmax(predicted_values, axis=1)
        return predicted_values

    def feature_importance(self):
        importances = self.model.feature_importances_
        std = np.std(
            [tree.feature_importances_ for tree in self.model.estimators_], axis=0
        )
        np.savez(
            f"{self.output_path}/saved_models/{self.model_task}/rf_feature_importance_{self.process_rate}.npz",
            importances=importances,
            std=std,
        )

    def save(self):
        joblib.dump(
            self.model,
            f"{self.output_path}/saved_models/{self.model_task}/rf_{self.process_rate}",
            compress=3,
        )

    def load(self):
        self.model = joblib.load(
            f"{self.output_path}/saved_models/{self.model_task}/rf_{self.process_rate}"
        )


# ---------------Gradient boosting (XGB)--------------- #
class XGB:
    def __init__(
        self, args,
        n_estimators=500, max_depth=10, learning_rate=0.02, min_child_weight=2, subsample=1.0, gamma=0.2, reg_alpha=0.1,
        reg_lambda=0.1, colsample_bytree=1.0, early_stopping_rounds=30, n_jobs=50, model_task=None, process_rate=None
    ):
        self.process_rate = args.process_rate if process_rate is None else process_rate
        self.model_task = args.model_task if model_task is None else model_task
        self.output_path = (
            args.output_path
            if model_task is None
            else f"{Path(args.output_path).parents[1]}/{args.integration_mode}_{args.timestep}"
        )
        self.transform = args.transform
        self.num_outputs = args.num_outputs
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.n_jobs = n_jobs
        self.random_state = args.seed
        self.early_stopping_rounds = early_stopping_rounds
        self.model = self.build()

    def build(self):
        model = (
            XGBRegressor if self.model_task == "regression" else XGBClassifier
        )
        return model(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            n_jobs=self.n_jobs,
            gamma=self.gamma,
            min_child_weight=self.min_child_weight,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            eval_metric=(
                ["mae", "rmse", "mape"]
                if self.model_task == "regression"
                else ["error"] if self.num_outputs == 2 else ["merror"]
            ),
            objective=(
                "reg:squarederror"
                if self.model_task == "regression"
                else "binary:logistic" if self.num_outputs == 2 else "multi:softmax"
            ),
            num_class=(
                self.num_outputs
                if self.model_task == "classification" and self.num_outputs > 2
                else None
            ),
            early_stopping_rounds=self.early_stopping_rounds,
        )

    def fit(self, X_train, y_train, X_val, y_val, tuning=False):
        self.model.fit(
            X_train, y_train, eval_set=[(X_val, y_val)], verbose=True
        )
        if not tuning:
            self.save()

    def predict(self, X):
        predicted_values = self.model.predict(X)
        if self.model_task == "regression" and self.transform == "log":
            predicted_values = np.exp(predicted_values)
        if self.model_task == "classification" and predicted_values.ndim > 1:
            predicted_values = np.argmax(predicted_values, axis=1)
        return predicted_values

    def save(self):
        joblib.dump(
            self.model,
            f"{self.output_path}/saved_models/{self.model_task}/xgb_{self.process_rate}",
            compress=3,
        )

    def load(self):
        self.model = joblib.load(
            f"{self.output_path}/saved_models/{self.model_task}/xgb_{self.process_rate}"
        )


class BaselineModel:
    def __init__(self, args):
        self.model_task = args.model_task
        self.output_path = args.output_path
        self.transform = args.transform
        self.model = self.build()

    def build(self):
        if self.model_task == "classification":
            return LogisticRegression(max_iter=1000)
        else:
            return LinearRegression()

    def fit(self, X, y):
        if self.model_task == "regression" and self.transform == "log":
            y = np.exp(y)
        self.model.fit(X, y)

    def predict(self, X):
        predicted_values = self.model.predict(X)
        return predicted_values
