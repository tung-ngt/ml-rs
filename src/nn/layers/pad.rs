use crate::{
    backend::{
        tensor::{pad::Pad, reshape::Reshape, subtensor::SubTensor},
        Backend,
    },
    nn::{
        dynamic_layer::{DynBackward, DynForward, DynGrad, DynInputGrad},
        Backward, Forward, InputGrad,
    },
    tensor::{
        datatype::DataType,
        pad::{pad2d_output_size, PaddingSize, PaddingType},
        Tensor,
    },
};

pub struct Pad2D<T>
where
    T: DataType,
{
    input_shape: Option<[usize; 4]>,
    pad_size: (PaddingSize, PaddingSize),
    pad_type: PaddingType<T>,
}

impl<T> Pad2D<T>
where
    T: DataType,
{
    pub fn new(pad_size: (PaddingSize, PaddingSize), pad_type: PaddingType<T>) -> Self {
        Self {
            input_shape: None,
            pad_size,
            pad_type,
        }
    }

    pub fn with_shape(
        input_shape: &[usize; 4],
        pad_size: (PaddingSize, PaddingSize),
        pad_type: PaddingType<T>,
    ) -> Self {
        Self {
            input_shape: Some(*input_shape),
            pad_size,
            pad_type,
        }
    }
}

impl<T, B> Forward<4, 4, T, B> for Pad2D<T>
where
    T: DataType,
    B: Pad,
{
    fn forward(&mut self, input: &Tensor<4, T, B>) -> Tensor<4, T, B> {
        input.pad2d(self.pad_size.clone(), self.pad_type.clone())
    }
}

pub struct Pad2DGrad<T, B>
where
    T: DataType,
    B: Backend,
{
    input: Tensor<4, T, B>,
}

impl<T, B> InputGrad<4, T, B> for Pad2DGrad<T, B>
where
    T: DataType,
    B: Backend,
{
    fn input(&self) -> Tensor<4, T, B> {
        self.input.clone()
    }
}

impl<T, B> Backward<4, 4, T, B> for Pad2D<T>
where
    T: DataType,
    B: SubTensor,
{
    type Grad = Pad2DGrad<T, B>;
    fn backward(&self, next_grad: &Tensor<4, T, B>) -> Self::Grad {
        let &[b, h, w, c] = next_grad.shape();
        let (top, bottom) = match self.pad_size.0 {
            PaddingSize::Same(p) => (p, p),
            PaddingSize::Diff(t, b) => (t, b),
        };

        let (left, right) = match self.pad_size.1 {
            PaddingSize::Same(p) => (p, p),
            PaddingSize::Diff(l, r) => (l, r),
        };
        Pad2DGrad {
            input: next_grad.subtensor(&[0..b, top..h - bottom, left..w - right, 0..c]),
        }
    }
}

impl<T, B> DynForward<T, B> for Pad2D<T>
where
    T: DataType,
    B: Pad + Reshape,
{
    fn dyn_forward(&mut self, input: &Tensor<2, T, B>) -> Tensor<2, T, B> {
        let input = input.reshape(
            self.input_shape
                .as_ref()
                .expect("must give image shape for dyn conv forward"),
        );
        Forward::forward(self, &input).flatten(Some(1), None)
    }
}

impl<T, B> DynBackward<T, B> for Pad2D<T>
where
    T: DataType,
    B: SubTensor + Reshape,
{
    fn dyn_backward(&self, next_grad: &Tensor<2, T, B>) -> DynGrad<T, B> {
        let image_shape = self
            .input_shape
            .as_ref()
            .expect("must give image shape for dyn conv backward");
        let output_shape = pad2d_output_size(image_shape, self.pad_size.clone());
        let next_grad = next_grad.reshape(&output_shape);
        DynGrad::Pad2D(Backward::backward(self, &next_grad))
    }
}

impl<T, B> DynInputGrad<T, B> for Pad2DGrad<T, B>
where
    T: DataType,
    B: Reshape,
{
    fn dyn_input(&self) -> Tensor<2, T, B> {
        self.input.flatten(Some(1), None)
    }
}

#[cfg(test)]
mod pad_test {
    use crate::backend::cpu::CPU;
    use crate::nn::{Backward, Forward, InputGrad};
    use crate::tensor;
    use crate::tensor::pad::PaddingSize;
    use crate::tensor::Tensor;

    use super::Pad2D;
    #[test]
    fn forward_backward() {
        let a: Tensor<_, _, CPU> = tensor!(1, 3, 3, 1 => [
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0,
            7.0, 8.0, 9.0
        ]);

        let b = tensor!(1, 5, 7, 1 => [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0,
            0.0, 0.0, 4.0, 5.0, 6.0, 0.0, 0.0,
            0.0, 0.0, 7.0, 8.0, 9.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        ]);

        let mut pad = Pad2D::new(
            (PaddingSize::Same(1), PaddingSize::Same(2)),
            tensor::pad::PaddingType::Zero,
        );

        let c = pad.forward(&a);

        assert!(b == c, "expected {}\n got {}", b.squeeze(0), c.squeeze(0));

        let next_grad: Tensor<_, _, CPU> = tensor!(1, 5, 7, 1 => [
            0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0,
            0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0,
            0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0,
            0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0,
            0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0
        ]);

        let expected_grad = tensor!(1, 3, 3, 1 => [
            1.0, 1.0, 1.0,
            1.0, 1.0, 1.0,
            1.0, 1.0, 1.0
        ]);

        let grad = pad.backward(&next_grad);

        assert!(expected_grad == grad.input());
    }
}
