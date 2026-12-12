use std::{array, ops};

use crate::{
    backend::{cpu::tensor::CPUTensor, rocm::device::CPUDevice, Backend},
    tensor::temp::{
        datatype::{DataType, FromDataType, LossyFromDataType, Zero},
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
        T: DataType + ops::Add<Output = T> + Default,
    {
        let a_shape = a_tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(a_shape);
        let no_elements = a_tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];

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
        T: DataType + ops::Sub<Output = T> + Default,
    {
        let a_shape = a_tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(a_shape);
        let no_elements = a_tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];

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
        T: DataType + ops::Mul<Output = T> + Default,
    {
        let a_shape = a_tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(a_shape);
        let no_elements = a_tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];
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
        T: DataType + ops::Div<Output = T> + Default,
    {
        let a_shape = a_tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(a_shape);
        let no_elements = a_tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];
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
        T: DataType + PartialEq,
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
        T: DataType + ops::Mul<Output = T> + Default,
    {
        let shape = tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(shape);
        let no_elements = tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];

        for flat_index in 0..no_elements {
            let multi_dim_index = Tensor::<D, T, Self>::flat_to_nd_index(flat_index, &strides);
            new_data[flat_index] = tensor[&multi_dim_index] * scaler;
        }

        Tensor::<D, T, Self>::with_data(shape, &strides, 0, new_data.into())
    }

    fn add_value<const D: usize, T>(tensor: &Tensor<D, T, Self>, value: T) -> Tensor<D, T, Self>
    where
        T: DataType + ops::Add<Output = T> + Default,
    {
        let shape = tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(shape);
        let no_elements = tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];

        for flat_index in 0..no_elements {
            let multi_dim_index = Tensor::<D, T, Self>::flat_to_nd_index(flat_index, &strides);
            new_data[flat_index] = tensor[&multi_dim_index] + value;
        }

        Tensor::<D, T, Self>::with_data(shape, &strides, 0, new_data.into())
    }

    fn value_sub<const D: usize, T>(value: T, tensor: &Tensor<D, T, Self>) -> Tensor<D, T, Self>
    where
        T: DataType + ops::Sub<Output = T> + Default,
    {
        let shape = tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(shape);
        let no_elements = tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];

        for flat_index in 0..no_elements {
            let multi_dim_index = Tensor::<D, T, Self>::flat_to_nd_index(flat_index, &strides);
            new_data[flat_index] = value - tensor[&multi_dim_index];
        }

        Tensor::<D, T, Self>::with_data(shape, &strides, 0, new_data.into())
    }

    fn value_div<const D: usize, T>(value: T, tensor: &Tensor<D, T, Self>) -> Tensor<D, T, Self>
    where
        T: DataType + ops::Div<Output = T> + Default,
    {
        let shape = tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(shape);
        let no_elements = tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];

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

        for flat_index in 0..no_elements {
            let multi_dim_index = Tensor::<D, f32, Self>::flat_to_nd_index(flat_index, &strides);
            new_data[flat_index] = tensor[&multi_dim_index].powi(value);
        }

        Tensor::<D, f32, Self>::with_data(shape, &strides, 0, new_data.into())
    }

    fn apply<const D: usize, T, M>(tensor: &Tensor<D, T, Self>, map: M) -> Tensor<D, T, Self>
    where
        T: DataType + Default,
        M: Fn(T) -> T,
    {
        let shape = tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(shape);
        let no_elements = tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];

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
        T: DataType + Default,
        M: FnMut(T) -> T,
    {
        let shape = tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(shape);
        let no_elements = tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];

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
        T: DataType + Default,
    {
        let shape = tensor.shape();
        let new_shape: [usize; D] = array::from_fn(|i| shape[new_dims[i]]);

        let new_strides = Tensor::<D, T, Self>::get_strides(&new_shape);
        let no_elements = tensor.no_elements();

        let mut new_data = vec![T::default(); no_elements];

        let mut old_multi_dim_index = [0; D];
        let mut remaining: usize;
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
        T: DataType + Zero + ops::Add<Output = T>,
    {
        let mut s = T::ZERO;
        let shape = tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(shape);
        for flat_index in 0..tensor.no_elements() {
            let multi_dim_index = Tensor::<D, T, Self>::flat_to_nd_index(flat_index, &strides);
            s = s + tensor[&multi_dim_index]
        }
        s
    }

    fn mean<const D: usize, T>(tensor: &Tensor<D, T, Self>) -> T
    where
        T: DataType + Zero + ops::Add<Output = T> + ops::Div<usize, Output = T>,
    {
        Self::sum(tensor) / tensor.no_elements()
    }

    fn var<const D: usize, T>(tensor: &Tensor<D, T, Self>) -> T
    where
        T: DataType
            + Zero
            + ops::Add<Output = T>
            + ops::Div<usize, Output = T>
            + ops::Neg<Output = T>
            + ops::Mul<Output = T>
            + Default,
    {
        let mean = Self::mean(tensor);

        let diff = Self::add_value(tensor, -mean);
        let square_diff = diff.mul_elem(&diff);
        let sum_square_diff = square_diff.sum();
        sum_square_diff / (tensor.no_elements() - 1)
    }

    fn sum_dim<const D: usize, T>(tensor: &Tensor<D, T, Self>, dim: usize) -> Tensor<D, T, Self>
    where
        T: DataType + ops::Add<Output = T> + Default,
    {
        let shape = tensor.shape();
        let mut new_shape = *shape;
        new_shape[dim] = 1;
        let new_strides = Tensor::<D, T, Self>::get_strides(&new_shape);

        let mut new_data = vec![T::default(); new_shape.iter().product()];

        for flat_index in 0..tensor.no_elements() {
            let multi_dim_index = Tensor::<D, T, Self>::flat_to_nd_index(flat_index, &new_strides);
            let mut sum_index = multi_dim_index;
            sum_index[dim] = 0;
            let flat_index = sum_index
                .iter()
                .zip(new_strides)
                .fold(0, |a, (i, s)| a + i * s);
            new_data[flat_index] = new_data[flat_index] + tensor[&multi_dim_index]
        }

        Tensor::<D, T, Self>::with_data(&new_shape, &new_strides, 0, new_data.into())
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
