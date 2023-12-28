# Activation Functions Documentation

This documentation provides details about various activation functions available in the `voodoo` library. Activation functions play a crucial role in neural networks by introducing non-linearity to the model, enabling it to learn complex patterns. The following sections describe the activation functions, including their call signatures, full names, and mathematical definitions.

## Activation Functions Overview

The `voodoo` library provides the following activation functions:

- `elu`
- `exp`
- `gelu`
- `hard_sigmoid`
- `linear`
- `mish`
- `relu`
- `selu`
- `sigmoid`
- `softmax`
- `softplus`
- `softsign`
- `swish`
- `tanh`

### Call Signature

The call signature for each activation function is as follows:

```python
fn activation_function(tensor: Tensor, *additional_parameters) raises -> Tensor
```

### Activation Functions Description and Mathematical Basis

#### ELU (Exponential Linear Unit)

```python
fn elu(tensor: Tensor) raises -> Tensor
```

**Full Name:** Exponential Linear Unit

**Mathematical Basis:** 
\[ f(x) = \begin{cases} x & \text{if } x \geq 0 \\ \alpha \cdot (e^x - 1) & \text{otherwise} \end{cases} \]
where \(\alpha\) is a small positive constant.

---

#### Exp (Exponential)

```python
fn exp(tensor: Tensor) raises -> Tensor
```

**Full Name:** Exponential Activation

**Mathematical Basis:**
\[ f(x) = e^x \]

---

#### GELU (Gaussian Error Linear Unit)

```python
fn gelu(tensor: Tensor) raises -> Tensor
```

**Full Name:** Gaussian Error Linear Unit

**Mathematical Basis:** 
\[ f(x) = 0.5 \cdot x \cdot \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}} \cdot (x + 0.044715 \cdot x^3)\right)\right) \]

---

#### Hard Sigmoid

```python
fn hard_sigmoid(tensor: Tensor) raises -> Tensor
```

**Full Name:** Hard Sigmoid

**Mathematical Basis:** 
\[ f(x) = \max(0, \min(1, 0.2 \cdot x + 0.5)) \]

---

#### Linear

```python
fn linear(tensor: Tensor) raises -> Tensor
```

**Full Name:** Linear Activation

**Mathematical Basis:** 
\[ f(x) = x \]

---

#### Mish

```python
fn mish(tensor: Tensor) raises -> Tensor
```

**Full Name:** Mish Activation

**Mathematical Basis:** 
\[ f(x) = x \cdot \tanh(\log(1 + e^x)) \]

---

#### ReLU (Rectified Linear Unit)

```python
fn relu(tensor: Tensor) raises -> Tensor
```

**Full Name:** Rectified Linear Unit

**Mathematical Basis:** 
\[ f(x) = \max(0, x) \]

---

#### SELU (Scaled Exponential Linear Unit)

```python
fn selu(tensor: Tensor) raises -> Tensor
```

**Full Name:** Scaled Exponential Linear Unit

**Mathematical Basis:** 
\[ f(x) = \lambda \cdot \begin{cases} x & \text{if } x > 0 \\ \alpha \cdot (e^x - 1) & \text{otherwise} \end{cases} \]
where \(\lambda\) and \(\alpha\) are constants.

---

#### Sigmoid

```python
fn sigmoid(tensor: Tensor) raises -> Tensor
```

**Full Name:** Sigmoid Activation

**Mathematical Basis:** 
\[ f(x) = \frac{1}{1 + e^{-x}} \]

---

#### Softmax

```python
fn softmax(tensor: Tensor, axis: Int = -1) raises -> Tensor
```

**Full Name:** Softmax Activation

**Mathematical Basis:** 
\[ f(x)_i = \frac{e^{x_i}}{\sum_{j} e^{x_j}} \]
for each element \(i\) along the specified axis.

---

#### Softplus

```python
fn softplus(tensor: Tensor) raises -> Tensor
```

**Full Name:** Softplus Activation

**Mathematical Basis:** 
\[ f(x) = \log(1 + e^x) \]

---

#### Softsign

```python
fn softsign(tensor: Tensor) raises -> Tensor
```

**Full Name:** Softsign Activation

**Mathematical Basis:** 
\[ f(x) = \frac{x}{1 + |x|} \]

---

#### Swish

```python
fn swish(tensor: Tensor) raises -> Tensor
```

**Full Name:** Swish Activation

**Mathematical Basis:** 
\[ f(x) = x \cdot \frac{1}{1 + e^{-x}} \]

---

#### Tanh

```python
fn tanh(tensor: Tensor) raises -> Tensor
```

**Full Name:** Hyperbolic Tangent

**Mathematical Basis:** 
\[ f(x) = \tanh(x) \]

