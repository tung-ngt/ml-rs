use crate::{
    backend::{cpu::CPU, tensor::subtensor::SubTensor, Backend},
    tensor::temp::{datatype::DataType, subtensor::TensorIndex, Tensor},
};

impl SubTensor for CPU
where
    Self: Backend,
{
    fn subvector<T>(vector: &Tensor<1, T, Self>, index: impl TensorIndex) -> Tensor<1, T, Self>
    where
        T: DataType,
    {
        let (start, end) = index.bound();
        let start = start.unwrap_or(0);
        let end = end.unwrap_or(vector.no_elements());

        let strides = vector.strides();
        let offset = vector.offset();

        Tensor::vector_with_data(
            end - start,
            strides[0],
            offset + start * strides[0],
            vector.storage.data.clone(),
        )
    }

    fn subtensor<const D: usize, T>(
        tensor: &Tensor<D, T, Self>,
        indices: &[impl TensorIndex; D],
    ) -> Tensor<D, T, Self>
    where
        T: DataType,
    {
        let shape = tensor.shape();

        let mut indices_bounds = [(0, 0); D];
        let mut new_shape = [0; D];
        for i in 0..shape.len() {
            let (start, end) = indices[i].bound();
            let start = start.unwrap_or(0);
            let end = end.unwrap_or(shape[i]);

            indices_bounds[i].0 = start;
            indices_bounds[i].1 = end;
            new_shape[i] = end - start;
        }

        let strides = tensor.strides();
        let offset = tensor.offset();

        let new_offset = strides
            .iter()
            .zip(indices_bounds)
            .fold(offset, |acc, (&stride, bound)| acc + stride * bound.0);
        Tensor::with_data(&new_shape, strides, new_offset, tensor.storage.data.clone())
    }

    fn row<T>(matrix: &Tensor<2, T, Self>, index: usize) -> Tensor<2, T, Self>
    where
        T: DataType,
    {
        let &[_, cols] = matrix.shape();
        let strides = matrix.strides();
        Tensor::matrix_with_data(
            1,
            cols,
            strides,
            matrix.offset() + index * strides[0],
            matrix.storage.data.clone(),
        )
    }

    fn col<T>(matrix: &Tensor<2, T, Self>, index: usize) -> Tensor<2, T, Self>
    where
        T: DataType,
    {
        let &[rows, _] = matrix.shape();
        Tensor::matrix_with_data(
            rows,
            1,
            matrix.strides(),
            matrix.offset() + index,
            matrix.storage.data.clone(),
        )
    }

    fn diag<T>(matrix: &Tensor<2, T, Self>) -> Tensor<1, T, Self>
    where
        T: DataType,
    {
        let &[rows, _] = matrix.shape();
        let new_stride = matrix.strides()[0] + 1;
        Tensor::vector_with_data(
            rows,
            new_stride,
            matrix.offset(),
            matrix.storage.data.clone(),
        )
    }

    fn submatrix<T>(
        matrix: &Tensor<2, T, Self>,
        row_index: impl TensorIndex,
        col_index: impl TensorIndex,
    ) -> Tensor<2, T, Self>
    where
        T: DataType,
    {
        let &[rows, cols] = matrix.shape();

        let (row_start, row_end) = row_index.bound();
        let row_start = row_start.unwrap_or(0);
        let row_end = row_end.unwrap_or(rows);

        let (col_start, col_end) = col_index.bound();
        let col_start = col_start.unwrap_or(0);
        let col_end = col_end.unwrap_or(cols);

        let strides = matrix.strides();
        let offset = matrix.offset();
        Tensor::matrix_with_data(
            row_end - row_start,
            col_end - col_start,
            strides,
            offset + row_start * strides[0] + col_start,
            matrix.storage.data.clone(),
        )
    }

    fn squeeze_2d<T>(tensor: &Tensor<2, T, Self>, removed_dim: usize) -> Tensor<1, T, Self>
    where
        T: DataType,
    {
        let &[rows, cols] = tensor.shape();
        let &[row_stride, col_stride] = tensor.strides();

        let new_shape = if removed_dim == 0 { cols } else { rows };

        let new_stride = if removed_dim == 0 {
            col_stride
        } else {
            row_stride
        };
        Tensor::vector_with_data(
            new_shape,
            new_stride,
            tensor.offset(),
            tensor.storage.data.clone(),
        )
    }

    fn squeeze_3d<T>(tensor: &Tensor<3, T, Self>, removed_dim: usize) -> Tensor<2, T, Self>
    where
        T: DataType,
    {
        let new_shape: Vec<_> = tensor
            .shape()
            .iter()
            .enumerate()
            .filter_map(|(i, s)| if i != removed_dim { Some(s) } else { None })
            .collect();

        let new_strides: Vec<_> = tensor
            .strides()
            .iter()
            .enumerate()
            .filter_map(|(i, s)| if i != removed_dim { Some(s) } else { None })
            .collect();

        Tensor::matrix_with_data(
            *new_shape[0],
            *new_shape[1],
            &[*new_strides[0], *new_strides[1]],
            tensor.offset(),
            tensor.storage.data.clone(),
        )
    }

    fn squeeze_4d<T>(tensor: &Tensor<4, T, Self>, removed_dim: usize) -> Tensor<3, T, Self>
    where
        T: DataType,
    {
        let new_shape: Vec<_> = tensor
            .shape()
            .iter()
            .enumerate()
            .filter_map(|(i, s)| if i != removed_dim { Some(s) } else { None })
            .collect();

        let new_shape = [*new_shape[0], *new_shape[1], *new_shape[2]];

        let new_strides: Vec<_> = tensor
            .strides()
            .iter()
            .enumerate()
            .filter_map(|(i, s)| if i != removed_dim { Some(s) } else { None })
            .collect();
        let new_strides = [*new_strides[0], *new_strides[1], *new_strides[2]];

        Tensor::with_data(
            &new_shape,
            &new_strides,
            tensor.offset(),
            tensor.storage.data.clone(),
        )
    }
}
