use std::fmt;

use crate::{
    backend::Backend,
    tensor::temp::{datatype::DataType, Tensor},
};

pub trait TensorDisplay
where
    Self: Backend,
{
    fn print_vector<T>(vector: &Tensor<1, T, Self>, f: &mut fmt::Formatter<'_>) -> fmt::Result
    where
        T: DataType + fmt::Display;
    fn print_matrix<T>(matrix: &Tensor<2, T, Self>, f: &mut fmt::Formatter<'_>) -> fmt::Result
    where
        T: DataType + fmt::Display;
    fn print_tensor3<T>(matrix: &Tensor<3, T, Self>, f: &mut fmt::Formatter<'_>) -> fmt::Result
    where
        T: DataType + fmt::Display;
}
