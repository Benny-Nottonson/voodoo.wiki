# Activation Functions
Activation functions play a crucial role in neural networks by introducing non-linearity, allowing the model to learn complex relationships and patterns. Here are various activation functions implemented in Mojo's machine learning library.

## Provided Functions

### Function `elu` (Exponential Linear Unit)
- **Function Signature:**
  ```mojo
  fn elu(tensor: Tensor) raises -> Tensor
  ```
- **Brief Explanation:**
  Applies the Exponential Linear Unit (ELU) activation function to the input tensor. ELU is a variant of the Rectified Linear Unit (ReLU) and is designed to capture both positive and negative values, preventing the "dying ReLU" problem.

### Function `exp` (Exponential Activation)
- **Function Signature:**
  ```mojo
  fn exp(tensor: Tensor) raises -> Tensor
  ```
- **Brief Explanation:**
  Calculates the element-wise exponential of the input tensor. This function is commonly used to introduce non-linearity in certain parts of the neural network.

### Function `gelu` (Gaussian Error Linear Unit)
- **Function Signature:**
  ```mojo
  fn gelu(tensor: Tensor) raises -> Tensor
  ```
- **Brief Explanation:**
  Applies the Gaussian Error Linear Unit (GELU) activation function to the input tensor. GELU is known for its smoothness and has been found to be effective in various deep learning applications.

### Function `hard_sigmoid` (Hard Sigmoid)
- **Function Signature:**
  ```mojo
  fn hard_sigmoid(tensor: Tensor) raises -> Tensor
  ```
- **Brief Explanation:**
  Computes the element-wise hard sigmoid of the input tensor. The hard sigmoid is a piecewise-linear approximation of the sigmoid function and is often used for faster computations.

### Function `linear`
- **Function Signature:**
  ```mojo
  fn linear(tensor: Tensor) raises -> Tensor
  ```
- **Brief Explanation:**
  Represents a linear activation function, effectively outputting the input tensor as is. This function is useful when a layer does not require non-linearity.

### Function `mish` (Mish)
- **Function Signature:**
  ```mojo
  fn mish(tensor: Tensor) raises -> Tensor
  ```
- **Brief Explanation:**
  Applies the Mish activation function to the input tensor. Mish is a novel activation function that has shown promising results in improving the training of deep neural networks.

### Function `relu` (Rectified Linear Unit)
- **Function Signature:**
  ```mojo
  fn relu(tensor: Tensor) raises -> Tensor
  ```
- **Brief Explanation:**
  Implements the Rectified Linear Unit (ReLU) activation function. ReLU is widely used due to its simplicity and effectiveness in promoting sparsity and mitigating the vanishing gradient problem.

### Function `selu` (Scaled Exponential Linear Unit)
- **Function Signature:**
  ```mojo
  fn selu(tensor: Tensor) raises -> Tensor
  ```
- **Brief Explanation:**
  Applies the Scaled Exponential Linear Unit (SELU) activation function to the input tensor. SELU is designed to maintain a constant mean and variance, promoting stable learning in deep networks.

### Function `sigmoid`
- **Function Signature:**
  ```mojo
  fn sigmoid(tensor: Tensor) raises -> Tensor
  ```
- **Brief Explanation:**
  Computes the element-wise sigmoid of the input tensor. Sigmoid is commonly used in binary classification problems, mapping values to the range (0, 1).

### Function `softmax`
- **Function Signature:**
  ```mojo
  fn softmax(tensor: Tensor, axis: Int = -1) raises -> Tensor
  ```
- **Brief Explanation:**
  Applies the softmax activation function along the specified axis of the input tensor. Softmax is often used in multi-class classification problems to convert raw scores into probability distributions.

### Function `softplus`
- **Function Signature:**
  ```mojo
  fn softplus(tensor: Tensor) raises -> Tensor
  ```
- **Brief Explanation:**
  Computes the element-wise softplus of the input tensor. Softplus is a smooth approximation of the ReLU function, useful when differentiability is crucial.

### Function `softsign`
- **Function Signature:**
  ```mojo
  fn softsign(tensor: Tensor) raises -> Tensor
  ```
- **Brief Explanation:**
  Applies the softsign activation function to the input tensor. Softsign is a smooth alternative to the hyperbolic tangent function.

### Function `swish`
- **Function Signature:**
  ```mojo
  fn swish(tensor: Tensor) raises -> Tensor
  ```
- **Brief Explanation:**
  Applies the Swish activation function to the input tensor. Swish is a self-gated activation function that has been found to perform well in deep learning models.

### Function `tanh` (Hyperbolic Tangent)
- **Function Signature:**
  ```mojo
  fn tanh(tensor: Tensor) raises -> Tensor
  ```
- **Brief Explanation:**
  Computes the element-wise hyperbolic tangent of the input tensor. Tanh is often used to map values to the range (-1, 1) and is useful in scenarios where negative and positive relationships need to be captured.