use crate::{
    backend::tensor::pooling::Pooling,
    tensor::temp::{datatype::DataType, Tensor},
};

pub fn pooling_output_shape(
    image_size: &[usize; 4],
    kernel_size: (usize, usize),
    strides: (usize, usize),
    dilation: (usize, usize),
) -> [usize; 4] {
    let &[b, h, w, c] = image_size;
    let h_out = (h - dilation.0 * (kernel_size.0 - 1) - 1) / strides.0 + 1;
    let w_out = (w - dilation.1 * (kernel_size.1 - 1) - 1) / strides.1 + 1;
    [b, h_out, w_out, c]
}

impl<T, B> Tensor<4, T, B>
where
    T: DataType,
    B: Pooling,
{
    #[allow(non_snake_case)]
    pub fn max_pool2d(
        &self,
        kernel_size: (usize, usize),
        strides: (usize, usize),
        dilations: (usize, usize),
    ) -> (Tensor<4, T, B>, Tensor<4, usize, B>) {
        B::max_pool2d(self, kernel_size, strides, dilations)
    }
}

#[cfg(test)]
mod pooling_tests {
    use crate::{backend::cpu::CPU, temp_tensor, tensor::temp::Tensor};

    #[test]
    fn max_pool() {
        let a: Tensor<_, _, CPU> = temp_tensor!(1, 4, 4, 1 => [
            1.0, 2.0, 5.0, 3.0,
            3.0, 4.0, 2.0, 1.0,
            3.0, 2.0, 3.0, 7.0,
            6.0, 1.0, 2.0, 1.0
        ]);

        let b = temp_tensor!(1, 2, 2, 1 => [
            4.0, 5.0,
            6.0, 7.0
        ]);

        let idx = temp_tensor!(1, 2, 2, 1 => [
            3, 0,
            2, 1
        ]);

        let (c, indices) = a.max_pool2d((2, 2), (2, 2), (1, 1));

        assert!(c == b);
        assert!(idx == indices);
    }

    #[test]
    fn max_pool_misalign() {
        let a: Tensor<_, _, CPU> = temp_tensor!(1, 4, 5, 1 => [
            1.0, 2.0, 5.0, 3.0, 10.0,
            3.0, 4.0, 2.0, 1.0, 10.0,
            3.0, 2.0, 3.0, 7.0, 10.0,
            6.0, 1.0, 2.0, 1.0, 10.0
        ]);

        let b = temp_tensor!(1, 2, 2, 1 => [
            4.0, 5.0,
            6.0, 7.0
        ]);

        let idx = temp_tensor!(1, 2, 2, 1 => [
            3, 0,
            2, 1
        ]);

        let (c, indices) = a.max_pool2d((2, 2), (2, 2), (1, 1));

        assert!(c == b);
        assert!(idx == indices);
    }
}
