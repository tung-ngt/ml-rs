use crate::{
    backend::{cpu::CPU, nn::loss::mse::MSEBackend},
    tensor::{
        datatype::{DataType, LossyFromDataType},
        Tensor,
    },
};

impl MSEBackend for CPU {
    fn mse_loss<const D: usize, T>(prediction: Tensor<D, T, Self>, target: Tensor<D, T, Self>) -> T
    where
        T: DataType + LossyFromDataType<usize>,
    {
        let diff = prediction.sub(&target);
        diff.mul_elem(&diff).sum() / T::lossy_from(prediction.no_elements())
    }

    fn mse_grad<const D: usize, T>(
        prediction: Tensor<D, T, Self>,
        target: Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self>
    where
        T: DataType + LossyFromDataType<usize>,
    {
        prediction
            .sub(&target)
            .scale((T::ONE + T::ONE) / T::lossy_from(prediction.no_elements()))
    }

    fn mse_loss_sum<const D: usize, T>(
        prediction: Tensor<D, T, Self>,
        target: Tensor<D, T, Self>,
    ) -> T
    where
        T: DataType,
    {
        let diff = prediction.sub(&target);
        diff.mul_elem(&diff).sum()
    }

    fn mse_grad_sum<const D: usize, T>(
        prediction: Tensor<D, T, Self>,
        target: Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self>
    where
        T: DataType,
    {
        prediction.sub(&target).scale(T::ONE + T::ONE)
    }

    fn mse_loss_mean_batch<const D: usize, T>(
        prediction: Tensor<D, T, Self>,
        target: Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self>
    where
        T: DataType + LossyFromDataType<usize>,
    {
        let diff = prediction.sub(&target);
        diff.mul_elem(&diff)
            .sum_dim(0)
            .scale(T::lossy_from(prediction.shape()[0]))
    }

    fn mse_grad_mean_batch<const D: usize, T>(
        prediction: Tensor<D, T, Self>,
        target: Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self>
    where
        T: DataType + LossyFromDataType<usize>,
    {
        prediction
            .sub(&target)
            .scale((T::ONE + T::ONE) / T::lossy_from(prediction.shape()[0]))
    }

    fn mse_loss_no_reduction<const D: usize, T>(
        prediction: Tensor<D, T, Self>,
        target: Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self>
    where
        T: DataType,
    {
        let diff = prediction.sub(&target);
        diff.mul_elem(&diff)
    }

    fn mse_grad_no_reduction<const D: usize, T>(
        prediction: Tensor<D, T, Self>,
        target: Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self>
    where
        T: DataType,
    {
        prediction.sub(&target).scale(T::ONE + T::ONE)
    }
}
