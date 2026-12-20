use crate::backend::tensor::math_ops::MathOps;
use crate::backend::tensor::stack::Stack;
use crate::backend::tensor::subtensor::SubTensor;
use crate::backend::Backend;
use crate::nn::dynamic_layer::{DynBackward, DynForward, DynGrad, DynInputGrad};
use crate::nn::{Backward, Forward, InputGrad};
use crate::tensor::datatype::{DataType, Exp};
use crate::tensor::Tensor;

#[derive(Default)]
pub struct Softmax<T, B>
where
    T: DataType,
    B: Backend,
{
    input_softmax: Option<Tensor<2, T, B>>,
}

impl<T, B> Forward<2, 2, T, B> for Softmax<T, B>
where
    T: DataType + Exp,
    B: MathOps,
{
    fn forward(&mut self, input: &Tensor<2, T, B>) -> Tensor<2, T, B> {
        let exp = input.apply(|x| x.exp());
        let sum = exp.sum_col();
        let sum = Tensor::value_div(T::ONE, &sum);
        let output = exp.col_mul(&sum);
        self.input_softmax = Some(output.clone());
        output
    }
}

pub struct SoftmaxGrad<T, B>
where
    T: DataType,
    B: Backend,
{
    input: Tensor<2, T, B>,
}

impl<T, B> InputGrad<2, T, B> for SoftmaxGrad<T, B>
where
    T: DataType,
    B: Backend,
{
    fn input(&self) -> Tensor<2, T, B> {
        self.input.clone()
    }
}

impl<T, B> Backward<2, 2, T, B> for Softmax<T, B>
where
    T: DataType,
    B: MathOps + SubTensor + Stack,
{
    type Grad = SoftmaxGrad<T, B>;
    fn backward(&self, next_grad: &Tensor<2, T, B>) -> Self::Grad {
        let input_softmax = self.input_softmax.as_ref().expect("havent forward");
        let &[batch, _no_feature] = input_softmax.shape();
        let mut grads: Vec<Tensor<1, T, B>> = Vec::new();
        for b in 0..batch {
            let output = input_softmax.row(b);
            let output_t = output.t();
            let diag = output.squeeze(0).to_diag();
            let softmax_jacobian = &diag - &(&output_t * &output);
            let batch_next_grad = next_grad.row(b);
            let softmax_grad = &batch_next_grad * &softmax_jacobian;
            grads.push(softmax_grad.squeeze(0));
        }
        let input_grad = Tensor::stack(&grads);
        Self::Grad { input: input_grad }
    }
}

impl<T, B> DynForward<T, B> for Softmax<T, B>
where
    T: DataType + Exp,
    B: MathOps,
{
    fn dyn_forward(&mut self, input: &Tensor<2, T, B>) -> Tensor<2, T, B> {
        Forward::forward(self, input)
    }
}

impl<T, B> DynBackward<T, B> for Softmax<T, B>
where
    T: DataType,
    B: MathOps + SubTensor + Stack,
{
    fn dyn_backward(&self, next_grad: &Tensor<2, T, B>) -> DynGrad<T, B> {
        DynGrad::Softmax(Backward::backward(self, next_grad))
    }
}

impl<T, B> DynInputGrad<T, B> for SoftmaxGrad<T, B>
where
    T: DataType,
    B: Backend,
{
    fn dyn_input(&self) -> Tensor<2, T, B> {
        self.input.clone()
    }
}

//impl DynLayer for Softmax {
//    fn forward(&mut self, input: &Tensor<2>) -> Tensor<2> {
//        Forward::forward(self, input)
//    }
//
//    fn backward(&self, next_grad: &Tensor<2>) -> DynGrad {
//        DynGrad::Softmax(Backward::backward(self, next_grad))
//    }
//
//    fn update(&mut self, _optimizer: &mut DynOptimizer, _grad: &DynGrad) {}
//}
