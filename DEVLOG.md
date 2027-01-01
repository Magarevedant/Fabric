# Devlogs
### 1 JAN 2027 - Some additional twicks

So i have added the evalute function so that i can track the lossess and accuracy of network over training loop. also i made train function print loss after every 500 epochs. 
during training this network on Iris dataset it turned out that its not really capable of classification output. I think it is due to how the output layer is created in _build function it uses len of output sample only. also should add softmax activation.

---
### 31 Dec 2026 - Done

I have additinally created the save and load functions, which saves the layers and biases array as .npz Also think of putting some already trained models here.

---
### 30 Dec 2026 - Gotcha

Finally got it and its working on XOR gate. I have built the predict function for model. there were few bugs as mentioned below which are fixed now:
- Back prop was using ReLU insted of its derivative
- code was crashing on epoch 2, self.x wasnt reseting on each epoch causing shape mismatch
---
### 29 Dec 2026 - How not to build a neural network

So there are so many bugs. i think forward prop is okay, but  back prop is total not working. the shapes are not matching and giving error on just 2nd layer. I think i should just reconstruct the flow of data between layers, and stop creating unnecessary lists, code is getting messy.

---
### 28 Dec 2026 - What am i doing???

I am going to build a modular NN, which with minor setup can be used for different cases. So modular library like struture is what im gonna build. I guess I have implimented the forward pass. 

