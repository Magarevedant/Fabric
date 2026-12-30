# Devlogs
### 30 Dec 2026 - Gotcha

finally got it andd its working on xor gate. There were few bugs in previous commit listed below:
- Back prop was using ReLU insted of its derivative
- code was crashing on epoch 2, self.x wasnt reseting on each epoch causing shape mismatch

### 30 Dec 2026 - A ray of hope

Seems like it is fixed. Shapes are not problem anymore and code is running without any error. One final change that i have to build a predict function  and automate layer building process in train function.

### 29 Dec 2026 - How not to build a neural network

So there are so many bugs. i think forward prop is okay, but  back prop is total not working. the shapes are not matching and giving error on just 2nd layer. I think i should just reconstruct the flow of data between layers, and stop creating unnecessary lists, code is getting messy.

### 28 Dec 2026 - What am i doing???

I am going to build a modular NN, which with minor setup can be used for different cases. So modular library like struture is what im gonna build. I guess I have implimented the forward pass. 

