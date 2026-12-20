use crate::{
    backend::Backend,
    tensor::{
        datatype::{DataType, LossyFromDataType},
        Tensor,
    },
};

pub trait MSEBackend
where
    Self: Backend,
{
    fn mse_loss<const D: usize, T>(prediction: Tensor<D, T, Self>, target: Tensor<D, T, Self>) -> T
    where
        T: DataType + LossyFromDataType<usize>;

    fn mse_grad<const D: usize, T>(
        prediction: Tensor<D, T, Self>,
        target: Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self>
    where
        T: DataType + LossyFromDataType<usize>;

    fn mse_loss_sum<const D: usize, T>(
        prediction: Tensor<D, T, Self>,
        target: Tensor<D, T, Self>,
    ) -> T
    where
        T: DataType;

    fn mse_grad_sum<const D: usize, T>(
        prediction: Tensor<D, T, Self>,
        target: Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self>
    where
        T: DataType;

    fn mse_loss_mean_batch<const D: usize, T>(
        prediction: Tensor<D, T, Self>,
        target: Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self>
    where
        T: DataType + LossyFromDataType<usize>;

    fn mse_grad_mean_batch<const D: usize, T>(
        prediction: Tensor<D, T, Self>,
        target: Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self>
    where
        T: DataType + LossyFromDataType<usize>;

    fn mse_loss_no_reduction<const D: usize, T>(
        prediction: Tensor<D, T, Self>,
        target: Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self>
    where
        T: DataType;

    fn mse_grad_no_reduction<const D: usize, T>(
        prediction: Tensor<D, T, Self>,
        target: Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self>
    where
        T: DataType;
}
