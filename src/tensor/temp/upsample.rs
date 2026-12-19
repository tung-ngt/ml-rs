use crate::{
    backend::tensor::upsample::Upsample,
    tensor::temp::{datatype::DataType, Tensor},
};

pub fn dilate_output_shape(image_shape: &[usize; 4], dilations: (usize, usize)) -> [usize; 4] {
    let &[b, h, w, c] = image_shape;
    let h_out = dilations.0 * (h - 1) + 1;
    let w_out = dilations.1 * (w - 1) + 1;
    [b, h_out, w_out, c]
}
impl<T, B> Tensor<4, T, B>
where
    T: DataType,
    B: Upsample,
{
    pub fn dilate2d(&self, dilations: (usize, usize)) -> Tensor<4, T, B> {
        B::dilate2d(self, dilations)
    }
}

#[cfg(test)]
mod test {
    use crate::{backend::cpu::CPU, temp_tensor, tensor::temp::Tensor};

    #[test]
    fn dilate() {
        let a: Tensor<_, _, CPU> = temp_tensor!(1, 3, 3, 1 => [
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0,
            7.0, 8.0, 9.0
        ]);

        let b = temp_tensor!(1, 7, 7, 1 => [
            1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            4.0, 0.0, 0.0, 5.0, 0.0, 0.0, 6.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            7.0, 0.0, 0.0, 8.0, 0.0, 0.0, 9.0
        ]);

        let c = a.dilate2d((3, 3));

        assert!(b == c);
    }
}
