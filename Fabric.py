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
        return np.maximum(0, self.x)
    def d_ReLU(self, x):
        return (x > 0).astype(float)
        
    def forward(self):
        for i in range(len(self.layers)):
        
            self.x = np.dot(self.x, self.layers[i]) + self.biases[i]
            if i != (len(self.layers) - 1): self.x = np.maximum(0, self.x)  # ReLU activation
            self.step_layer.append(self.x)
        
        return self.x

    def backward(self):
        self.step_layer.append(self.y)
        for i in reversed(range(len(self.step_layer) - 1)):
            print(i)
            error = self.step_layer[i + 1] - self.step_layer[i]
            print(len(self.step_layer), len(self.layers))
            print(self.step_layer[i+1].shape, self.step_layer[i].shape)
            delta = self.d_ReLU(self.step_layer[i]) * error
            print(self.layers[i].shape, error.shape, delta.shape)
            #print(self.layers[i])
            #print(error)
            #print(delta)
            self.layers[i] -= 0.01 * delta
        

    def train(self, x, y, epochs=1):
        for epoch in range(epochs):
            self.x = x
            self.y = y
            self.step_layer = []
            self.forward()
            self.backward()

    def get_state(self):
        return {
            "hidden_layer": self.hidden_layer,
            "layers": [layer.shape for layer in self.layers],
            "biases": [bias.shape for bias in self.biases],
            "Output": self.x
        }


model = Fabric(hidden_layer=2)
model._build(input_features=2, input_samples=3, output_features=1)


X = np.array([[0.5, 0.7], [0.2, 0.8], [0.1, 0.9]])
Y = np.array([[0.1], [0.9], [0.8]])
model.train(X, Y)

state = model.get_state()
print(state)
