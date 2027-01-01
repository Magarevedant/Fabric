import numpy as np

rng = np.random.default_rng(78)

class Fabric:
    def __init__(self, hidden_layers = (8, 6)):
        self.hidden_layer = list(hidden_layers)
        self.layers = []
        self.biases = []
        self.step_layer = []
        self.x = None
        self.y = None

    def _build(self, input_features, input_samples, output_features):
        self.in_dim = input_features
        self.out_dim = output_features

        for neurons in self.hidden_layer:
            layer = rng.normal(0, np.sqrt(2/ self.in_dim), size=(self.in_dim, neurons))
            bias = np.zeros((1, neurons))
            self.layers.append(layer)
            self.biases.append(bias)
            self.in_dim = neurons
        self.layers.append(rng.normal(0, np.sqrt(2/ self.in_dim), size=(self.in_dim, self.out_dim)))
        self.biases.append(np.zeros((1, self.out_dim)))

    def ReLU(self, x):
        return np.maximum(0, x)
    def d_ReLU(self, x):
        return (x > 0).astype(float)
        
    def forward(self):
        for i in range(len(self.layers)):
            self.x = np.dot(self.x, self.layers[i]) + self.biases[i]
            if i != (len(self.layers) - 1): self.x = np.maximum(0, self.x)  # ReLU activation
            self.step_layer.append(self.x)
        
        return self.x

    def backward(self):
        
        delta = (self.step_layer[-1] - self.y) / len(self.y)  
        for i in reversed(range(len(self.layers))):
            a_prev = self.step_layer[i]
            dw = a_prev.T @ delta
            db = np.sum(delta, axis=0, keepdims=True)

            if i > 0:
                delta = (delta @ self.layers[i].T) * self.d_ReLU(self.step_layer[i])

            self.layers[i] -= self.lr * dw
            self.biases[i] -= self.lr * db
        

    def train(self, x, y, lr=0.01, epochs=1000):
        if not self.layers: self._build(input_features=len(x[0]), input_samples=len(x), output_features=len(y[0]))
        self.y = y
        self.lr = lr
        for epoch in range(epochs):
            self.x = x
            self.step_layer = [x]
            self.forward()
            if epoch % 500 == 0:
                loss = np.mean((self.step_layer[-1] - y) ** 2)
                print(f"Epoch {epoch}: Loss = {loss:.6f}")
            self.backward()

    def predict(self, x):
        y = x
        for i in range(len(self.layers)):
            y = np.dot(y, self.layers[i]) + self.biases[i]
            if i != (len(self.layers) - 1): y = self.ReLU(y)

        return y

    def evaluate(self, x, y, detailed=False):
        pred = self.predict(x)
        pred_flat = np.ravel(pred)
        y_flat = np.ravel(y).astype(int)
        pred_ = np.round(pred_flat).astype(int)
        acc = np.mean(pred_ == y_flat) * 100
        mse = np.mean((pred_flat - y_flat) ** 2)
        
        if not detailed:
            print(f"Accuracy: {acc:.2f}%, MSE: {mse:.3f}")
        if detailed:
            print(f"Predictions: {pred_flat}")
            print(f"Actual: {y_flat}")
            print(f"Rounded Predictions: {pred_}")
            print(f"Correct Predictions: {pred_ == y_flat}")
            print(f"Mean Squared Error: {mse:.3f}")
            print(f"Accuracy: {acc:.2f}%")
            return acc, mse, pred_flat, y_flat, pred_

        return acc, mse

    def save(self, filename):
        if not self.layers:
            raise ValueError("Model has no layers to save. Call train() first.")
        if not filename.endswith(".npz"):
            filename += ".npz"
        np.savez(
            filename,
            **{f"layer_{i}": w for i, w in enumerate(self.layers)},
            **{f"bias_{i}": b for i, b in enumerate(self.biases)},
        )

    def load(self, filename):
        if not filename.endswith(".npz"):
            filename += ".npz"
        with np.load(filename) as d:
            n_layers = sum(1 for k in d.files if k.startswith("layer_"))
            if n_layers == 0:
                raise ValueError(f"No layers found in '{filename}'.")
            self.layers = [d[f"layer_{i}"] for i in range(n_layers)]
            self.biases = [d[f"bias_{i}"] for i in range(n_layers)]

        self.hidden_layer = [w.shape[1] for w in self.layers[:-1]]
        self.step_layer = []
    def get_state(self):
        return {
            "hidden_layer": self.hidden_layer,
            "layers": [layer.shape for layer in self.layers],
            "biases": [bias.shape for bias in self.biases],
            "Output": self.x
        }

if __name__ == "__main__":
    model = Fabric([10])
    X = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    Y = np.array([[1], [1], [0], [0]])
    model.train(X, Y)
    #model.save("models/first")
    model.evaluate([1,0], [1], True)