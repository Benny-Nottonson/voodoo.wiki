# Loss Functions Documentation

The `Loss` struct provides implementations for various loss functions commonly used in training neural networks. This documentation outlines the available loss functions and their characteristics.

## Loss Struct

```python
struct Loss[T: DType, name: String]:
    var pred: Tensor[T]
    var true: Tensor[T]
    var _calculate: fn(Tensor[T], Tensor[T]) raises -> Tensor[T]

    fn __init__(inout self) raises:
        # Constructor logic mapping loss function names to implementations
```

### Available Loss Functions

The `Loss` struct supports the following loss functions:

- **Mean Squared Error (MSE)**
  ```python
  name: "mse"
  calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]
  ```

- **Binary Crossentropy**
  ```python
  name: "binary_crossentropy"
  calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]
  ```

- **Categorical Crossentropy**
  ```python
  name: "categorical_crossentropy"
  calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]
  ```

- **Cosine Similarity**
  ```python
  name: "cosine_similarity"
  calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]
  ```

- **Hinge Loss**
  ```python
  name: "hinge"
  calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]
  ```

- **Huber Loss**
  ```python
  name: "huber"
  calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]
  ```

- **KL Divergence**
  ```python
  name: "kl_divergence"
  calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]
  ```

- **Log Cosh Loss**
  ```python
  name: "log_cosh"
  calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]
  ```

- **Mean Absolute Error (MAE)**
  ```python
  name: "mae"
  calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]
  ```

- **Mean Absolute Percentage Error (MAPE)**
  ```python
  name: "mape"
  calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]
  ```

- **Poisson Loss**
  ```python
  name: "poisson"
  calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]
  ```

- **Squared Hinge Loss**
  ```python
  name: "squared_hinge"
  calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]
  ```

### Usage Example

```python
# Example usage of the Loss struct
loss_mse = Loss[Float32, "mse"]()
loss_value = loss_mse.calculate(predictions, true_labels)
```

Note: Replace `Float32` with the desired data type for the tensor.

# Loss Function Mathematical Basis

This section provides a brief explanation of the mathematical basis for each loss function implemented within the `Loss` struct.

## Mean Squared Error (MSE)

```python
calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]:
    return reduce[T]((x, y) => (x - y) * (x - y), true, pred, 0)
```

## Binary Crossentropy

```python
calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]:
    return reduce[T]((x, y) => -x * log(y) - (1 - x) * log(1 - y), true, pred, 0)
```

## Categorical Crossentropy

```python
calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]:
    return reduce[T]((x, y) => -x * log(y), true, pred, 0)
```

## Cosine Similarity

```python
calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]:
    return reduce[T]((x, y) => x * y, true, pred, 0)
```

## Hinge Loss

```python
calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]:
    return reduce[T]((x, y) => max(0, 1 - x * y), true, pred, 0)
```

## Huber Loss

```python
calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]:
    return reduce[T]((x, y) => if abs(x - y) <= 1 then 0.5 * (x - y) * (x - y) else abs(x - y) - 0.5 end, true, pred, 0)
```

## KL Divergence

```python
calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]:
    return reduce[T]((x, y) => x * log(x / y), true, pred, 0)
```

## Log Cosh Loss

```python
calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]:
    return reduce[T]((x, y) => log(cosh(x - y)), true, pred, 0)
```

## Mean Absolute Error (MAE)

```python
calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]:
    return reduce[T]((x, y) => abs(x - y), true, pred, 0)
```

## Mean Absolute Percentage Error (MAPE)

```python
calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]:
    yt = true + 1e-7
    yp = pred + 1e-7
    return reduce[T]((x, y) => abs(x - y) / x, yt, yp, 0)
```

## Poisson Loss

```python
calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]:
    eps = 1e-7
    return reduce[T]((x, y) => y - x * log(y + eps), true, pred, 0)
```

## Squared Hinge Loss

```python
calculate(pred: Tensor[T], true: Tensor[T]) raises -> Tensor[T]:
    eps = 1e-7
    return reduce[T]((x, y) => max(0, 1 - x * y) * max(0, 1 - x * y), true, pred, 0)
```

These mathematical formulas represent the loss calculations for each loss function implemented in the `Loss` struct.