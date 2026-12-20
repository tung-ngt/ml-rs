use std::{collections::VecDeque, ops};

use crate::{
    backend::{nn::optimizer::sgd::SGDBackend, tensor::reshape::Reshape, AllOpsBackend, Backend},
    nn::{
        dynamic_layer::{DynBackward, DynForward, DynGrad, DynInputGrad, DynLayer},
        Backward, Forward, InputGrad, Optimizer, Update,
    },
    tensor::{
        datatype::{DataType, Exp, LossyFromDataType},
        Tensor,
    },
};

pub struct Stack<T, B>
where
    T: DataType,
    B: Backend,
{
    layers: Vec<DynLayer<T, B>>,
}

impl<T, B> Stack<T, B>
where
    T: DataType,
    B: Backend,
{
    pub fn new(layers: Vec<DynLayer<T, B>>) -> Self {
        Self { layers }
    }
}

pub struct StackGrad<T, B>
where
    T: DataType,
    B: Backend,
{
    layers: Vec<DynGrad<T, B>>,
}

impl<T, B> InputGrad<2, T, B> for StackGrad<T, B>
where
    T: DataType,
    B: Reshape,
{
    fn input(&self) -> Tensor<2, T, B> {
        self.layers[0].input()
    }
}

impl<T, B> Forward<2, 2, T, B> for Stack<T, B>
where
    T: DataType + ops::Neg<Output = T> + Exp,
    B: AllOpsBackend,
{
    fn forward(&mut self, input: &Tensor<2, T, B>) -> Tensor<2, T, B> {
        let mut input = input.clone();
        for l in self.layers.iter_mut() {
            input = l.forward(&input)
        }
        input
    }
}

impl<T, B> Backward<2, 2, T, B> for Stack<T, B>
where
    T: DataType + ops::Neg<Output = T> + Exp,
    B: AllOpsBackend,
{
    type Grad = StackGrad<T, B>;

    fn backward(&self, next_grad: &Tensor<2, T, B>) -> Self::Grad {
        let mut grads = VecDeque::with_capacity(self.layers.len());
        let mut next_grad = next_grad.clone();
        for l in self.layers.iter().rev() {
            let grad = l.backward(&next_grad);
            next_grad = grad.input().clone();
            grads.push_front(grad);
        }
        StackGrad {
            layers: grads.into(),
        }
    }
}

impl<T, B> Update<B> for Stack<T, B>
where
    T: DataType + LossyFromDataType<f32>,
    B: SGDBackend,
{
    type Grad = StackGrad<T, B>;

    fn update<O>(&mut self, optimizer: &mut O, grad: &Self::Grad)
    where
        O: Optimizer<B>,
    {
        for (l, g) in self.layers.iter_mut().zip(&grad.layers) {
            l.update(optimizer, g);
        }
    }
}

impl<T, B> DynForward<T, B> for Stack<T, B>
where
    T: DataType + ops::Neg<Output = T> + Exp,
    B: AllOpsBackend,
{
    fn dyn_forward(&mut self, input: &Tensor<2, T, B>) -> Tensor<2, T, B> {
        Forward::forward(self, input)
    }
}

impl<T, B> DynBackward<T, B> for Stack<T, B>
where
    T: DataType + ops::Neg<Output = T> + Exp,
    B: AllOpsBackend,
{
    fn dyn_backward(&self, next_grad: &Tensor<2, T, B>) -> DynGrad<T, B> {
        DynGrad::Stack(Backward::backward(self, next_grad))
    }
}

impl<T, B> DynInputGrad<T, B> for StackGrad<T, B>
where
    T: DataType,
    B: Reshape,
{
    fn dyn_input(&self) -> Tensor<2, T, B> {
        InputGrad::input(self)
    }
}
