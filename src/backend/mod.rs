use crate::{
    backend::{device::Device, device_tensor::DeviceTensor},
    tensor::temp::{
        datatype::{DataType, FromDataType, LossyFromDataType, Zero},
        Tensor,
    },
};

use std::ops;

pub mod cpu;
pub mod device;
pub mod device_tensor;
pub mod rocm;
pub mod to_backend;

pub trait Backend
where
    Self: Sized,
{
    type DeviceTensor<T>: DeviceTensor<T>
    where
        T: DataType;

    type Device: Device;

    fn add<const D: usize, T>(
        _a_tensor: &Tensor<D, T, Self>,
        _b_tensor: &Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self>
    where
        T: DataType + ops::Add<Output = T> + Default,
    {
        unimplemented!()
    }

    fn sub<const D: usize, T>(
        _a_tensor: &Tensor<D, T, Self>,
        _b_tensor: &Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self>
    where
        T: DataType + ops::Sub<Output = T> + Default,
    {
        unimplemented!()
    }

    fn mul_elem<const D: usize, T>(
        _a_tensor: &Tensor<D, T, Self>,
        _b_tensor: &Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self>
    where
        T: DataType + ops::Mul<Output = T> + Default,
    {
        unimplemented!()
    }

    fn div_elem<const D: usize, T>(
        _a_tensor: &Tensor<D, T, Self>,
        _b_tensor: &Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self>
    where
        T: DataType + ops::Div<Output = T> + Default,
    {
        unimplemented!()
    }

    fn equals<const D: usize, T>(
        _a_tensor: &Tensor<D, T, Self>,
        _b_tensor: &Tensor<D, T, Self>,
    ) -> bool
    where
        T: DataType + PartialEq,
    {
        unimplemented!()
    }

    fn scale<const D: usize, T>(_tensor: &Tensor<D, T, Self>, _scaler: T) -> Tensor<D, T, Self>
    where
        T: DataType + ops::Mul<Output = T> + Default,
    {
        unimplemented!()
    }

    fn add_value<const D: usize, T>(_tensor: &Tensor<D, T, Self>, _value: T) -> Tensor<D, T, Self>
    where
        T: DataType + ops::Add<Output = T> + Default,
    {
        unimplemented!()
    }

    fn value_sub<const D: usize, T>(_value: T, _tensor: &Tensor<D, T, Self>) -> Tensor<D, T, Self>
    where
        T: DataType + ops::Sub<Output = T> + Default,
    {
        unimplemented!()
    }

    fn value_div<const D: usize, T>(_value: T, _tensor: &Tensor<D, T, Self>) -> Tensor<D, T, Self>
    where
        T: DataType + ops::Div<Output = T> + Default,
    {
        unimplemented!()
    }

    fn powf<const D: usize>(_tensor: &Tensor<D, f32, Self>, _value: f32) -> Tensor<D, f32, Self> {
        unimplemented!()
    }

    fn powi<const D: usize>(_tensor: &Tensor<D, f32, Self>, _value: i32) -> Tensor<D, f32, Self> {
        unimplemented!()
    }

    fn apply<const D: usize, T, M>(_tensor: &Tensor<D, T, Self>, _map: M) -> Tensor<D, T, Self>
    where
        T: DataType + Default,
        M: Fn(T) -> T,
    {
        unimplemented!()
    }

    fn apply_mut<const D: usize, T, M>(_tensor: &Tensor<D, T, Self>, _map: M) -> Tensor<D, T, Self>
    where
        T: DataType + Default,
        M: FnMut(T) -> T,
    {
        unimplemented!()
    }

    fn transpose<const D: usize, T>(
        _tensor: &Tensor<D, T, Self>,
        _new_dims: &[usize; D],
    ) -> Tensor<D, T, Self>
    where
        T: DataType + Default,
    {
        unimplemented!()
    }

    fn sum<const D: usize, T>(_tensor: &Tensor<D, T, Self>) -> T
    where
        T: DataType + Zero + ops::Add<Output = T>,
    {
        unimplemented!()
    }

    fn mean<const D: usize, T>(_tensor: &Tensor<D, T, Self>) -> T
    where
        T: DataType + Zero + ops::Add<Output = T> + ops::Div<usize, Output = T>,
    {
        unimplemented!()
    }

    fn var<const D: usize, T>(_tensor: &Tensor<D, T, Self>) -> T
    where
        T: DataType
            + Zero
            + ops::Add<Output = T>
            + ops::Div<usize, Output = T>
            + ops::Neg<Output = T>
            + ops::Mul<Output = T>
            + Default,
    {
        unimplemented!()
    }

    fn sum_dim<const D: usize, T>(_tensor: &Tensor<D, T, Self>, _dim: usize) -> Tensor<D, T, Self>
    where
        T: DataType + ops::Add<Output = T> + Default,
    {
        unimplemented!()
    }

    fn row_add<T>(_matrix: &Tensor<2, T, Self>, _vector: &Tensor<1, T, Self>) -> Tensor<2, T, Self>
    where
        T: DataType,
    {
        unimplemented!()
    }

    fn col_add<T>(_matrix: &Tensor<2, T, Self>, _vector: &Tensor<1, T, Self>) -> Tensor<2, T, Self>
    where
        T: DataType,
    {
        unimplemented!()
    }

    fn row_mul<T>(_matrix: &Tensor<2, T, Self>, _vector: &Tensor<1, T, Self>) -> Tensor<2, T, Self>
    where
        T: DataType,
    {
        unimplemented!()
    }

    fn col_mul<T>(_matrix: &Tensor<2, T, Self>, _vector: &Tensor<1, T, Self>) -> Tensor<2, T, Self>
    where
        T: DataType,
    {
        unimplemented!()
    }

    fn dot<T>(_a_vector: &Tensor<1, T, Self>, _b_vector: &Tensor<1, T, Self>) -> Tensor<1, T, Self>
    where
        T: DataType,
    {
        unimplemented!()
    }

    fn to_diag<T>(_vector: &Tensor<1, T, Self>) -> Tensor<2, T, Self>
    where
        T: DataType,
    {
        unimplemented!()
    }

    fn matmul<T>(
        _a_matrix: &Tensor<2, T, Self>,
        _b_matrix: &Tensor<2, T, Self>,
    ) -> Tensor<2, T, Self>
    where
        T: DataType,
    {
        unimplemented!()
    }

    fn t<T>(_matrix: &Tensor<2, T, Self>) -> Tensor<2, T, Self>
    where
        T: DataType,
    {
        unimplemented!()
    }

    fn sum_row<T>(_matrix: &Tensor<2, T, Self>) -> Tensor<1, T, Self>
    where
        T: DataType,
    {
        unimplemented!()
    }

    fn sum_col<T>(_matrix: &Tensor<2, T, Self>) -> Tensor<1, T, Self>
    where
        T: DataType,
    {
        unimplemented!()
    }

    fn max_col<T>(_matrix: &Tensor<2, T, Self>) -> (Tensor<1, T, Self>, Tensor<1, T, Self>)
    where
        T: DataType,
    {
        unimplemented!()
    }

    fn max_row<T>(_matrix: &Tensor<2, T, Self>) -> (Tensor<1, T, Self>, Tensor<1, T, Self>)
    where
        T: DataType,
    {
        unimplemented!()
    }

    fn min_col<T>(_matrix: &Tensor<2, T, Self>) -> (Tensor<1, T, Self>, Tensor<1, T, Self>)
    where
        T: DataType,
    {
        unimplemented!()
    }

    fn min_row<T>(_matrix: &Tensor<2, T, Self>) -> (Tensor<1, T, Self>, Tensor<1, T, Self>)
    where
        T: DataType,
    {
        unimplemented!()
    }

    fn batch_matmul<T>(
        _batch_matrices: &Tensor<3, T, Self>,
        _b_matrix: &Tensor<2, T, Self>,
    ) -> Tensor<3, T, Self>
    where
        T: DataType,
    {
        unimplemented!()
    }

    fn cast<const D: usize, InType, OutType>(
        tensor: &Tensor<D, InType, Self>,
    ) -> Tensor<D, OutType, Self>
    where
        InType: DataType,
        OutType: DataType,
        OutType: FromDataType<InType>;

    fn cast_lossy<const D: usize, InType, OutType>(
        tensor: &Tensor<D, InType, Self>,
    ) -> Tensor<D, OutType, Self>
    where
        InType: DataType,
        OutType: DataType,
        OutType: LossyFromDataType<InType>;
}
