use std::{array, ops};

use crate::{
    backend::{cpu::tensor::CPUTensor, rocm::device::CPUDevice, Backend},
    tensor::temp::{
        datatype::{DataType, FromDataType, LossyFromDataType},
        Tensor,
    },
};

pub mod device;
pub mod tensor;

pub struct CPU {}
impl Backend for CPU {
    type DeviceTensor<T>
        = CPUTensor<T>
    where
        T: DataType;

    type Device = CPUDevice;

    fn add<const D: usize, T>(
        a_tensor: &Tensor<D, T, Self>,
        b_tensor: &Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self>
    where
        T: DataType,
    {
        let a_shape = a_tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(a_shape);
        let no_elements = a_tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];

        #[allow(clippy::needless_range_loop)]
        for flat_index in 0..no_elements {
            let multi_dim_index = Tensor::<D, T, Self>::flat_to_nd_index(flat_index, &strides);
            new_data[flat_index] = a_tensor[&multi_dim_index] + b_tensor[&multi_dim_index]
        }

        Tensor::<D, T, Self>::with_data(a_shape, &strides, 0, new_data.into())
    }

    fn sub<const D: usize, T>(
        a_tensor: &Tensor<D, T, Self>,
        b_tensor: &Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self>
    where
        T: DataType,
    {
        let a_shape = a_tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(a_shape);
        let no_elements = a_tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];

        #[allow(clippy::needless_range_loop)]
        for flat_index in 0..no_elements {
            let multi_dim_index = Tensor::<D, T, Self>::flat_to_nd_index(flat_index, &strides);
            new_data[flat_index] = a_tensor[&multi_dim_index] - b_tensor[&multi_dim_index]
        }

        Tensor::<D, T, Self>::with_data(a_shape, &strides, 0, new_data.into())
    }

    fn mul_elem<const D: usize, T>(
        a_tensor: &Tensor<D, T, Self>,
        b_tensor: &Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self>
    where
        T: DataType,
    {
        let a_shape = a_tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(a_shape);
        let no_elements = a_tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];
        #[allow(clippy::needless_range_loop)]
        for flat_index in 0..no_elements {
            let multi_dim_index = Tensor::<D, T, Self>::flat_to_nd_index(flat_index, &strides);
            new_data[flat_index] = a_tensor[&multi_dim_index] * b_tensor[&multi_dim_index]
        }
        Tensor::<D, T, Self>::with_data(a_shape, &strides, 0, new_data.into())
    }

    fn div_elem<const D: usize, T>(
        a_tensor: &Tensor<D, T, Self>,
        b_tensor: &Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self>
    where
        T: DataType,
    {
        let a_shape = a_tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(a_shape);
        let no_elements = a_tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];
        #[allow(clippy::needless_range_loop)]
        for flat_index in 0..no_elements {
            let multi_dim_index = Tensor::<D, T, Self>::flat_to_nd_index(flat_index, &strides);
            new_data[flat_index] = a_tensor[&multi_dim_index] / b_tensor[&multi_dim_index]
        }
        Tensor::<D, T, Self>::with_data(a_shape, &strides, 0, new_data.into())
    }

    fn equals<const D: usize, T>(
        a_tensor: &Tensor<D, T, Self>,
        b_tensor: &Tensor<D, T, Self>,
    ) -> bool
    where
        T: DataType,
    {
        let a_shape = a_tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(a_shape);
        let no_elements = a_tensor.no_elements();
        for flat_index in 0..no_elements {
            let multi_dim_index = Tensor::<D, T, Self>::flat_to_nd_index(flat_index, &strides);
            if a_tensor[&multi_dim_index] != b_tensor[&multi_dim_index] {
                return false;
            }
        }
        true
    }

    fn scale<const D: usize, T>(tensor: &Tensor<D, T, Self>, scaler: T) -> Tensor<D, T, Self>
    where
        T: DataType,
    {
        let shape = tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(shape);
        let no_elements = tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];

        #[allow(clippy::needless_range_loop)]
        for flat_index in 0..no_elements {
            let multi_dim_index = Tensor::<D, T, Self>::flat_to_nd_index(flat_index, &strides);
            new_data[flat_index] = tensor[&multi_dim_index] * scaler;
        }

        Tensor::<D, T, Self>::with_data(shape, &strides, 0, new_data.into())
    }

    fn add_value<const D: usize, T>(tensor: &Tensor<D, T, Self>, value: T) -> Tensor<D, T, Self>
    where
        T: DataType,
    {
        let shape = tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(shape);
        let no_elements = tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];

        #[allow(clippy::needless_range_loop)]
        for flat_index in 0..no_elements {
            let multi_dim_index = Tensor::<D, T, Self>::flat_to_nd_index(flat_index, &strides);
            new_data[flat_index] = tensor[&multi_dim_index] + value;
        }

        Tensor::<D, T, Self>::with_data(shape, &strides, 0, new_data.into())
    }

    fn value_sub<const D: usize, T>(value: T, tensor: &Tensor<D, T, Self>) -> Tensor<D, T, Self>
    where
        T: DataType,
    {
        let shape = tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(shape);
        let no_elements = tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];

        #[allow(clippy::needless_range_loop)]
        for flat_index in 0..no_elements {
            let multi_dim_index = Tensor::<D, T, Self>::flat_to_nd_index(flat_index, &strides);
            new_data[flat_index] = value - tensor[&multi_dim_index];
        }

        Tensor::<D, T, Self>::with_data(shape, &strides, 0, new_data.into())
    }

    fn value_div<const D: usize, T>(value: T, tensor: &Tensor<D, T, Self>) -> Tensor<D, T, Self>
    where
        T: DataType,
    {
        let shape = tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(shape);
        let no_elements = tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];

        #[allow(clippy::needless_range_loop)]
        for flat_index in 0..no_elements {
            let multi_dim_index = Tensor::<D, T, Self>::flat_to_nd_index(flat_index, &strides);
            new_data[flat_index] = value / tensor[&multi_dim_index];
        }

        Tensor::<D, T, Self>::with_data(shape, &strides, 0, new_data.into())
    }

    fn powf<const D: usize>(tensor: &Tensor<D, f32, Self>, value: f32) -> Tensor<D, f32, Self> {
        let shape = tensor.shape();
        let strides = Tensor::<D, f32, Self>::get_strides(shape);
        let no_elements = tensor.no_elements();

        let mut new_data = vec![f32::default(); no_elements];

        #[allow(clippy::needless_range_loop)]
        for flat_index in 0..no_elements {
            let multi_dim_index = Tensor::<D, f32, Self>::flat_to_nd_index(flat_index, &strides);
            new_data[flat_index] = tensor[&multi_dim_index].powf(value);
        }

        Tensor::<D, f32, Self>::with_data(shape, &strides, 0, new_data.into())
    }

    fn powi<const D: usize>(tensor: &Tensor<D, f32, Self>, value: i32) -> Tensor<D, f32, Self> {
        let shape = tensor.shape();
        let strides = Tensor::<D, f32, Self>::get_strides(shape);
        let no_elements = tensor.no_elements();

        let mut new_data = vec![f32::default(); no_elements];

        #[allow(clippy::needless_range_loop)]
        for flat_index in 0..no_elements {
            let multi_dim_index = Tensor::<D, f32, Self>::flat_to_nd_index(flat_index, &strides);
            new_data[flat_index] = tensor[&multi_dim_index].powi(value);
        }

        Tensor::<D, f32, Self>::with_data(shape, &strides, 0, new_data.into())
    }

    fn apply<const D: usize, T, M>(tensor: &Tensor<D, T, Self>, map: M) -> Tensor<D, T, Self>
    where
        T: DataType,
        M: Fn(T) -> T,
    {
        let shape = tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(shape);
        let no_elements = tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];

        #[allow(clippy::needless_range_loop)]
        for flat_index in 0..no_elements {
            let multi_dim_index = Tensor::<D, T, Self>::flat_to_nd_index(flat_index, &strides);
            new_data[flat_index] = map(tensor[&multi_dim_index]);
        }

        Tensor::<D, T, Self>::with_data(shape, &strides, 0, new_data.into())
    }

    fn apply_mut<const D: usize, T, M>(
        tensor: &Tensor<D, T, Self>,
        mut map: M,
    ) -> Tensor<D, T, Self>
    where
        T: DataType,
        M: FnMut(T) -> T,
    {
        let shape = tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(shape);
        let no_elements = tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];

        #[allow(clippy::needless_range_loop)]
        for flat_index in 0..no_elements {
            let multi_dim_index = Tensor::<D, T, Self>::flat_to_nd_index(flat_index, &strides);
            new_data[flat_index] = map(tensor[&multi_dim_index]);
        }

        Tensor::<D, T, Self>::with_data(shape, &strides, 0, new_data.into())
    }

    fn transpose<const D: usize, T>(
        tensor: &Tensor<D, T, Self>,
        new_dims: &[usize; D],
    ) -> Tensor<D, T, Self>
    where
        T: DataType,
    {
        let shape = tensor.shape();
        let new_shape: [usize; D] = array::from_fn(|i| shape[new_dims[i]]);

        let new_strides = Tensor::<D, T, Self>::get_strides(&new_shape);
        let no_elements = tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];

        let mut old_multi_dim_index = [0; D];
        let mut remaining: usize;
        #[allow(clippy::needless_range_loop)]
        for flat_index in 0..no_elements {
            remaining = flat_index;
            for (d, dim) in new_strides.iter().enumerate() {
                old_multi_dim_index[new_dims[d]] = remaining / dim;
                remaining %= dim;
            }
            assert!(
                remaining == 0,
                "Failed mapping flat_index {} to multidimentional index {:?}. Remaining: {}. index {:?}",
                flat_index,
                new_shape,
                remaining,
                old_multi_dim_index
            );

            new_data[flat_index] = tensor[&old_multi_dim_index];
        }

        Tensor::<D, T, Self>::with_data(&new_shape, &new_strides, 0, new_data.into())
    }

    fn sum<const D: usize, T>(tensor: &Tensor<D, T, Self>) -> T
    where
        T: DataType,
    {
        let mut s = T::ZERO;
        let shape = tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(shape);
        for flat_index in 0..tensor.no_elements() {
            let multi_dim_index = Tensor::<D, T, Self>::flat_to_nd_index(flat_index, &strides);
            s += tensor[&multi_dim_index]
        }
        s
    }

    fn mean<const D: usize, T>(tensor: &Tensor<D, T, Self>) -> T
    where
        T: DataType + FromDataType<usize>,
    {
        Self::sum(tensor) / T::from(tensor.no_elements())
    }

    fn var<const D: usize, T>(tensor: &Tensor<D, T, Self>) -> T
    where
        T: DataType + ops::Neg<Output = T> + FromDataType<usize>,
    {
        let mean = Self::mean(tensor);

        let diff = Self::add_value(tensor, -mean);
        let square_diff = diff.mul_elem(&diff);
        let sum_square_diff = square_diff.sum();
        sum_square_diff / T::from(tensor.no_elements() - 1)
    }

    fn sum_dim<const D: usize, T>(tensor: &Tensor<D, T, Self>, dim: usize) -> Tensor<D, T, Self>
    where
        T: DataType,
    {
        let shape = tensor.shape();
        let mut new_shape = *shape;
        new_shape[dim] = 1;
        let new_strides = Tensor::<D, T, Self>::get_strides(&new_shape);

        let mut new_data = vec![T::ZERO; new_shape.iter().product()];

        for flat_index in 0..tensor.no_elements() {
            let multi_dim_index = Tensor::<D, T, Self>::flat_to_nd_index(flat_index, &new_strides);
            let mut sum_index = multi_dim_index;
            sum_index[dim] = 0;
            let flat_index = sum_index
                .iter()
                .zip(new_strides)
                .fold(0, |a, (i, s)| a + i * s);
            new_data[flat_index] += tensor[&multi_dim_index]
        }

        Tensor::<D, T, Self>::with_data(&new_shape, &new_strides, 0, new_data.into())
    }

    fn row_add<T>(matrix: &Tensor<2, T, Self>, vector: &Tensor<1, T, Self>) -> Tensor<2, T, Self>
    where
        T: DataType,
    {
        let &[rows, cols] = matrix.shape();
        let stride = cols;
        let mut new_data = vec![T::default(); rows * cols];

        for i in 0..rows {
            for j in 0..cols {
                new_data[i * stride + j] = matrix[(i, j)] + vector[j];
            }
        }

        Tensor::<2, T, Self>::matrix_with_data(rows, cols, &[stride, 1], 0, new_data.into())
    }

    fn col_add<T>(matrix: &Tensor<2, T, Self>, vector: &Tensor<1, T, Self>) -> Tensor<2, T, Self>
    where
        T: DataType,
    {
        let &[rows, cols] = matrix.shape();
        let stride = cols;
        let mut new_data = vec![T::default(); rows * cols];

        for j in 0..cols {
            for i in 0..rows {
                new_data[i * stride + j] = matrix[(i, j)] + vector[i];
            }
        }

        Tensor::<2, T, Self>::matrix_with_data(rows, cols, &[stride, 1], 0, new_data.into())
    }

    fn row_mul<T>(matrix: &Tensor<2, T, Self>, vector: &Tensor<1, T, Self>) -> Tensor<2, T, Self>
    where
        T: DataType,
    {
        let &[rows, cols] = matrix.shape();
        let stride = cols;
        let mut new_data = vec![T::default(); rows * cols];

        for i in 0..rows {
            for j in 0..cols {
                new_data[i * stride + j] = matrix[(i, j)] * vector[j];
            }
        }

        Tensor::<2, T, Self>::matrix_with_data(rows, cols, &[stride, 1], 0, new_data.into())
    }

    fn col_mul<T>(matrix: &Tensor<2, T, Self>, vector: &Tensor<1, T, Self>) -> Tensor<2, T, Self>
    where
        T: DataType,
    {
        let &[rows, cols] = matrix.shape();
        let stride = cols;
        let mut new_data = vec![T::default(); rows * cols];

        for j in 0..cols {
            for i in 0..rows {
                new_data[i * stride + j] = matrix[(i, j)] * vector[i];
            }
        }

        Tensor::<2, T, Self>::matrix_with_data(rows, cols, &[stride, 1], 0, new_data.into())
    }

    fn dot<T>(a_vector: &Tensor<1, T, Self>, b_vector: &Tensor<1, T, Self>) -> Tensor<1, T, Self>
    where
        T: DataType,
    {
        let a_data = &a_vector.storage.data;
        let b_data = &b_vector.storage.data;

        let dot_value = a_data
            .iter()
            .zip(b_data.iter())
            .fold(T::default(), |acc, (&a, &b)| acc + (a * b));

        Tensor::<1, T, Self>::vector_filled(1, dot_value)
    }

    fn to_diag<T>(vector: &Tensor<1, T, Self>) -> Tensor<2, T, Self>
    where
        T: DataType,
    {
        let no_elements = vector.no_elements();
        let mut data = vec![T::default(); no_elements * no_elements];

        for i in 0..no_elements {
            data[i * no_elements + i] = vector[i];
        }

        Tensor::<2, T, Self>::matrix_with_data(
            no_elements,
            no_elements,
            &[no_elements, 1],
            0,
            data.into(),
        )
    }

    fn matmul<T>(a_matrix: &Tensor<2, T, Self>, b_matrix: &Tensor<2, T, Self>) -> Tensor<2, T, Self>
    where
        T: DataType,
    {
        let &[a_rows, a_cols] = a_matrix.shape();
        let &[_b_rows, b_cols] = b_matrix.shape();
        let inner_dimension = a_cols;
        let stride = b_cols;

        let mut data = vec![T::ZERO; a_rows * b_cols];

        for i in 0..a_rows {
            for j in 0..b_cols {
                for k in 0..inner_dimension {
                    data[i * stride + j] += a_matrix[(i, k)] * b_matrix[(k, j)]
                }
            }
        }
        Tensor::<2, T, Self>::matrix_with_data(a_rows, b_cols, &[stride, 1], 0, data.into())
    }

    fn t<T>(matrix: &Tensor<2, T, Self>) -> Tensor<2, T, Self>
    where
        T: DataType,
    {
        let &[rows, cols] = matrix.shape();

        let mut new_data = vec![T::default(); rows * cols];

        let stride = rows;
        for i in 0..rows {
            for j in 0..cols {
                new_data[j * stride + i] = matrix[(i, j)];
            }
        }
        Tensor::<2, T, Self>::matrix_with_data(cols, rows, &[stride, 1], 0, new_data.into())
    }

    fn sum_row<T>(matrix: &Tensor<2, T, Self>) -> Tensor<1, T, Self>
    where
        T: DataType,
    {
        let &[rows, cols] = matrix.shape();

        let mut new_data = vec![T::ZERO; cols];
        for i in 0..rows {
            for j in 0..cols {
                new_data[j] += matrix[(i, j)];
            }
        }

        Tensor::<1, T, Self>::vector_with_data(cols, 1, 0, new_data.into())
    }

    fn sum_col<T>(matrix: &Tensor<2, T, Self>) -> Tensor<1, T, Self>
    where
        T: DataType,
    {
        let &[rows, cols] = matrix.shape();

        let mut new_data = vec![T::ZERO; rows];
        for i in 0..rows {
            for j in 0..cols {
                new_data[i] += matrix[(i, j)];
            }
        }

        Tensor::<1, T, Self>::vector_with_data(rows, 1, 0, new_data.into())
    }

    fn max_col<T>(matrix: &Tensor<2, T, Self>) -> (Tensor<1, T, Self>, Tensor<1, usize, Self>)
    where
        T: DataType,
    {
        let &[rows, cols] = matrix.shape();

        let mut max_data = vec![T::MIN; rows];
        let mut index_data = vec![0; rows];
        for i in 0..rows {
            for j in 0..cols {
                let value = matrix[(i, j)];
                if value >= max_data[i] {
                    max_data[i] = value;
                    index_data[i] = j;
                }
            }
        }

        (
            Tensor::<1, T, Self>::vector_with_data(rows, 1, 0, max_data.into()),
            Tensor::<1, usize, Self>::vector_with_data(rows, 1, 0, index_data.into()),
        )
    }

    fn max_row<T>(matrix: &Tensor<2, T, Self>) -> (Tensor<1, T, Self>, Tensor<1, usize, Self>)
    where
        T: DataType,
    {
        let &[rows, cols] = matrix.shape();

        let mut max_data = vec![T::MIN; cols];
        let mut index_data = vec![0; cols];
        for j in 0..cols {
            for i in 0..rows {
                let value = matrix[(i, j)];
                if value >= max_data[j] {
                    max_data[j] = value;
                    index_data[j] = i;
                }
            }
        }

        (
            Tensor::<1, T, Self>::vector_with_data(cols, 1, 0, max_data.into()),
            Tensor::<1, usize, Self>::vector_with_data(cols, 1, 0, index_data.into()),
        )
    }

    fn min_col<T>(matrix: &Tensor<2, T, Self>) -> (Tensor<1, T, Self>, Tensor<1, usize, Self>)
    where
        T: DataType,
    {
        let &[rows, cols] = matrix.shape();

        let mut max_data = vec![T::MAX; rows];
        let mut index_data = vec![0; rows];
        for i in 0..rows {
            for j in 0..cols {
                let value = matrix[(i, j)];
                if value <= max_data[i] {
                    max_data[i] = value;
                    index_data[i] = j;
                }
            }
        }

        (
            Tensor::<1, T, Self>::vector_with_data(rows, 1, 0, max_data.into()),
            Tensor::<1, usize, Self>::vector_with_data(rows, 1, 0, index_data.into()),
        )
    }

    fn min_row<T>(matrix: &Tensor<2, T, Self>) -> (Tensor<1, T, Self>, Tensor<1, usize, Self>)
    where
        T: DataType,
    {
        let &[rows, cols] = matrix.shape();

        let mut max_data = vec![T::MAX; cols];
        let mut index_data = vec![0; cols];
        for j in 0..cols {
            for i in 0..rows {
                let value = matrix[(i, j)];
                if value <= max_data[j] {
                    max_data[j] = value;
                    index_data[j] = i;
                }
            }
        }

        (
            Tensor::<1, T, Self>::vector_with_data(cols, 1, 0, max_data.into()),
            Tensor::<1, usize, Self>::vector_with_data(cols, 1, 0, index_data.into()),
        )
    }

    fn batch_matmul<T>(
        batch_matrices: &Tensor<3, T, Self>,
        b_matrix: &Tensor<2, T, Self>,
    ) -> Tensor<3, T, Self>
    where
        T: DataType,
    {
        let &[batch, a_rows, a_cols] = batch_matrices.shape();
        let &[_b_rows, b_cols] = b_matrix.shape();
        let output_shape = [batch, a_rows, b_cols];
        let strides = Tensor::<3, T, Self>::get_strides(&output_shape);
        let inner_dimension = a_cols;

        let mut data = vec![T::ZERO; output_shape.iter().product()];

        for b in 0..batch {
            for i in 0..a_rows {
                for j in 0..b_cols {
                    for k in 0..inner_dimension {
                        data[b * strides[0] + i * strides[1] + j] +=
                            batch_matrices[(b, i, k)] * b_matrix[(k, j)]
                    }
                }
            }
        }
        Tensor::<3, T, Self>::with_data(&output_shape, &strides, 0, data.into())
    }

    fn cast<const D: usize, InType, OutType>(
        tensor: &Tensor<D, InType, Self>,
    ) -> Tensor<D, OutType, Self>
    where
        InType: DataType,
        OutType: DataType + FromDataType<InType>,
    {
        let data = tensor
            .storage
            .data
            .iter()
            .copied()
            .map(FromDataType::from)
            .collect();

        Tensor {
            storage: CPUTensor { data },
            device: tensor.device,
            offset: tensor.offset,
            shape: tensor.shape,
            strides: tensor.strides,
        }
    }

    fn cast_lossy<const D: usize, InType, OutType>(
        tensor: &Tensor<D, InType, Self>,
    ) -> Tensor<D, OutType, Self>
    where
        InType: DataType,
        OutType: DataType + LossyFromDataType<InType>,
    {
        let data = tensor
            .storage
            .data
            .iter()
            .copied()
            .map(LossyFromDataType::lossy_from)
            .collect();

        Tensor {
            storage: CPUTensor { data },
            device: tensor.device,
            offset: tensor.offset,
            shape: tensor.shape,
            strides: tensor.strides,
        }
    }
}
