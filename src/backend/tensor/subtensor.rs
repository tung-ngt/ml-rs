use crate::{
    backend::Backend,
    tensor::temp::{datatype::DataType, subtensor::TensorIndex, Tensor},
};

pub trait SubTensor
where
    Self: Backend,
{
    fn subvector<T>(vector: &Tensor<1, T, Self>, index: impl TensorIndex) -> Tensor<1, T, Self>
    where
        T: DataType;

    fn subtensor<const D: usize, T>(
        tensor: &Tensor<D, T, Self>,
        indices: &[impl TensorIndex; D],
    ) -> Tensor<D, T, Self>
    where
        T: DataType;

    fn row<T>(matrix: &Tensor<2, T, Self>, index: usize) -> Tensor<2, T, Self>
    where
        T: DataType;
    fn col<T>(matrix: &Tensor<2, T, Self>, index: usize) -> Tensor<2, T, Self>
    where
        T: DataType;
    fn diag<T>(matrix: &Tensor<2, T, Self>) -> Tensor<1, T, Self>
    where
        T: DataType;
    fn submatrix<T>(
        matrix: &Tensor<2, T, Self>,
        row_index: impl TensorIndex,
        col_index: impl TensorIndex,
    ) -> Tensor<2, T, Self>
    where
        T: DataType;

    fn squeeze_2d<T>(tensor: &Tensor<2, T, Self>, removed_dim: usize) -> Tensor<1, T, Self>
    where
        T: DataType;

    fn squeeze_3d<T>(tensor: &Tensor<3, T, Self>, removed_dim: usize) -> Tensor<2, T, Self>
    where
        T: DataType;

    fn squeeze_4d<T>(tensor: &Tensor<4, T, Self>, removed_dim: usize) -> Tensor<3, T, Self>
    where
        T: DataType;
}
