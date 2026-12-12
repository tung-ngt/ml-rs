use std::sync::Arc;

use crate::{
    backend::device_tensor::{
        DeviceTensor, DeviceTensorDefault, DeviceTensorIdentity, DeviceTensorOne, DeviceTensorZero,
    },
    tensor::temp::datatype::{DataType, One, Zero},
};

pub struct ROCmTensor<T>
where
    T: DataType,
{
    pub data: Vec<T>,
}

impl<T> DeviceTensor<T> for ROCmTensor<T>
where
    T: DataType,
{
    fn with_data(_data: Arc<[T]>) -> Self {
        unimplemented!()
    }
    fn filled(_size: usize, _value: T) -> Self {
        unimplemented!()
    }

    fn random<G>(_size: usize, _random_generator: &mut G) -> Self
    where
        G: FnMut() -> T,
    {
        unimplemented!()
    }

    fn index(&self, _flat_index: usize) -> &T {
        unimplemented!()
    }
}

impl<T> DeviceTensorDefault<T> for ROCmTensor<T>
where
    T: DataType + Default,
{
    fn default(_size: usize) -> Self {
        unimplemented!()
    }

    fn empty() -> Self {
        unimplemented!()
    }
}

impl<T> DeviceTensorOne<T> for ROCmTensor<T>
where
    T: DataType + One,
{
    fn ones(_size: usize) -> Self {
        unimplemented!()
    }
}

impl<T> DeviceTensorZero<T> for ROCmTensor<T>
where
    T: DataType + Zero,
{
    fn zeros(_size: usize) -> Self {
        unimplemented!()
    }
}

impl<T> DeviceTensorIdentity<T> for ROCmTensor<T>
where
    T: DataType + One + Zero,
{
    fn identity(_size: usize) -> Self {
        unimplemented!()
    }
}

//impl<T> Tensor<2, T, ROCm>
//where
//    T: DataType + One,
//{
//    pub fn matrix_ones(_rows: usize, _cols: usize) -> Self {
//        unimplemented!();
//        //assert!(rows > 0, "Rows must be greater than 0");
//        //assert!(cols > 0, "Cols must be greater than 0");
//        //
//        //let data = vec![T::ONE; rows * cols];
//        //let shape = [rows, cols];
//        //Self {
//        //    storage: CPUTensor { data: data.into() },
//        //    device: CPUDevice {},
//        //    offset: 0,
//        //    strides: Self::get_strides(&shape),
//        //    shape,
//        //}
//    }
//}
