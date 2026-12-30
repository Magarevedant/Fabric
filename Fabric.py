import numpy as np

rng = np.random.default_rng(78)

class Fabric:
    def __init__(self, hidden_layer = 1):
        self.hidden_layer = hidden_layer
        self.layers = []
        self.biases = []
        self.step_layer = []
        self.x = None
        self.y = None

    def _build(self, input_features, input_samples, output_features):
        for _ in range(self.hidden_layer):
            layer = rng.normal(0, np.sqrt(1/ input_features), size=(input_features, input_features))
            bias = rng.uniform(-1, 1, size=(1, input_features))
            self.layers.append(layer)
            self.biases.append(bias)
        self.layers.append(rng.normal(0, np.sqrt(1/ input_features), size=(input_features, output_features)))
        self.biases.append(rng.uniform(-1, 1, size=(1, output_features)))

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
        
        delta = self.y - self.step_layer[-1]
        for i in reversed(range(len(self.layers))):
            a_prev = self.step_layer[i]
            dw = a_prev.T @ delta
            db = np.sum(delta, axis=0, keepdims=True)

            if i > 0:
                delta = (delta @ self.layers[i].T) * self.d_ReLU(a_prev)

            self.layers[i] += self.lr * dw
            self.biases[i] += self.lr * db
        

    def train(self, x, y, lr=0.01, epochs=1000):
        if not self.layers: self._build(input_features=len(x[0]), input_samples=len(x), output_features=len(y[0]))
        self.y = y
        self.lr = lr
        for epoch in range(epochs):
            self.x = x
            self.step_layer = [x]
            self.forward()
            self.backward()

    def predict(self, x):
        y = x
        for i in range(len(self.layers)):
            y = np.dot(y, self.layers[i]) + self.biases[i]
            if i != (len(self.layers) - 1): y = self.ReLU(y)

        return y

    def get_state(self):
        return {
            "hidden_layer": self.hidden_layer,
            "layers": [layer.shape for layer in self.layers],
            "biases": [bias.shape for bias in self.biases],
            "Output": self.x
        }

if __name__ == "__main__":
    model = Fabric(hidden_layer=1)
    X = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    Y = np.array([[1], [1], [0], [0]])
    model.train(X, Y)
    print(model.predict([1,0]))