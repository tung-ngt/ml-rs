use std::marker;

use super::reduction;
use crate::backend::nn::loss::mse::MSEBackend;
use crate::nn::Loss;
use crate::tensor::datatype::{DataType, LossyFromDataType};
use crate::tensor::Tensor;

#[derive(Default)]
pub struct MSE<R, B>
where
    R: reduction::Reduction,
    B: MSEBackend,
{
    _marker: marker::PhantomData<R>,
    _marker1: marker::PhantomData<B>,
}

impl<B> MSE<reduction::Mean, B>
where
    B: MSEBackend,
{
    pub fn loss<const D: usize, T>(
        &mut self,
        prediction: Tensor<D, T, B>,
        target: Tensor<D, T, B>,
    ) -> T
    where
        T: DataType + LossyFromDataType<usize>,
    {
        assert!(
            prediction.shape() == target.shape(),
            "MSE prediction {:?} and target {:?} have different shape",
            prediction.shape(),
            target.shape()
        );
        B::mse_loss(prediction, target)
    }
}

impl<const D: usize, T, B> Loss<D, T, B> for MSE<reduction::Mean, B>
where
    T: DataType + LossyFromDataType<usize>,
    B: MSEBackend,
{
    fn loss_grad(
        &mut self,
        prediction: Tensor<D, T, B>,
        target: Tensor<D, T, B>,
    ) -> Tensor<D, T, B> {
        assert!(
            prediction.shape() == target.shape(),
            "MSE prediction {:?} and target {:?} have different shape",
            prediction.shape(),
            target.shape()
        );
        B::mse_grad(prediction, target)
    }
}

impl<B> MSE<reduction::Sum, B>
where
    B: MSEBackend,
{
    pub fn loss<const D: usize, T>(
        &mut self,
        prediction: Tensor<D, T, B>,
        target: Tensor<D, T, B>,
    ) -> T
    where
        T: DataType,
    {
        assert!(
            prediction.shape() == target.shape(),
            "MSE prediction {:?} and target {:?} have different shape",
            prediction.shape(),
            target.shape()
        );
        B::mse_loss_sum(prediction, target)
    }
}

impl<const D: usize, T, B> Loss<D, T, B> for MSE<reduction::Sum, B>
where
    T: DataType,
    B: MSEBackend,
{
    fn loss_grad(
        &mut self,
        prediction: Tensor<D, T, B>,
        target: Tensor<D, T, B>,
    ) -> Tensor<D, T, B> {
        assert!(
            prediction.shape() == target.shape(),
            "MSE prediction {:?} and target {:?} have different shape",
            prediction.shape(),
            target.shape()
        );
        B::mse_grad_sum(prediction, target)
    }
}

impl<B> MSE<reduction::NoReduction, B>
where
    B: MSEBackend,
{
    pub fn loss<const D: usize, T>(
        &mut self,
        prediction: Tensor<D, T, B>,
        target: Tensor<D, T, B>,
    ) -> Tensor<D, T, B>
    where
        T: DataType,
    {
        assert!(
            prediction.shape() == target.shape(),
            "MSE prediction {:?} and target {:?} have different shape",
            prediction.shape(),
            target.shape()
        );
        B::mse_loss_no_reduction(prediction, target)
    }
}

impl<const D: usize, T, B> Loss<D, T, B> for MSE<reduction::NoReduction, B>
where
    T: DataType,
    B: MSEBackend,
{
    fn loss_grad(
        &mut self,
        prediction: Tensor<D, T, B>,
        target: Tensor<D, T, B>,
    ) -> Tensor<D, T, B> {
        assert!(
            prediction.shape() == target.shape(),
            "MSE prediction {:?} and target {:?} have different shape",
            prediction.shape(),
            target.shape()
        );
        B::mse_grad_no_reduction(prediction, target)
    }
}

impl<B> MSE<reduction::MeanBatch, B>
where
    B: MSEBackend,
{
    pub fn loss<const D: usize, T>(
        &mut self,
        prediction: Tensor<D, T, B>,
        target: Tensor<D, T, B>,
    ) -> Tensor<D, T, B>
    where
        T: DataType + LossyFromDataType<usize>,
    {
        assert!(
            prediction.shape() == target.shape(),
            "MSE prediction {:?} and target {:?} have different shape",
            prediction.shape(),
            target.shape()
        );
        B::mse_loss_mean_batch(prediction, target)
    }
}

impl<const D: usize, T, B> Loss<D, T, B> for MSE<reduction::MeanBatch, B>
where
    T: DataType + LossyFromDataType<usize>,
    B: MSEBackend,
{
    fn loss_grad(
        &mut self,
        prediction: Tensor<D, T, B>,
        target: Tensor<D, T, B>,
    ) -> Tensor<D, T, B> {
        assert!(
            prediction.shape() == target.shape(),
            "MSE prediction {:?} and target {:?} have different shape",
            prediction.shape(),
            target.shape()
        );
        B::mse_grad_mean_batch(prediction, target)
    }
}
