use crate::{
    backend::tensor::reshape::Reshape,
    tensor::temp::{datatype::DataType, Tensor},
};

pub fn flatten_output_shape<const INPUT_DIMENSIONS: usize, const OUTPUT_DIMENSIONS: usize>(
    input_shape: &[usize; INPUT_DIMENSIONS],
    start: Option<usize>,
    stop: Option<usize>,
) -> [usize; OUTPUT_DIMENSIONS] {
    let mut new_shape = [1; OUTPUT_DIMENSIONS];

    let start = start.unwrap_or(0);
    let stop = stop.unwrap_or(INPUT_DIMENSIONS);

    let flatten_dims = start..stop;

    let mut n = OUTPUT_DIMENSIONS;
    for (i, s) in input_shape.iter().enumerate().rev() {
        if !flatten_dims.contains(&i) || i == INPUT_DIMENSIONS - 1 {
            n -= 1;
        }
        new_shape[n] *= *s;
    }
    new_shape
}

impl<const IN_D: usize, T, B> Tensor<IN_D, T, B>
where
    T: DataType,
    B: Reshape,
{
    pub fn flatten<const OUT_D: usize>(
        &self,
        start: Option<usize>,
        stop: Option<usize>,
    ) -> Tensor<OUT_D, T, B> {
        B::flatten(self, start, stop)
    }

    pub fn reshape<const OUT_D: usize>(&self, new_shape: &[usize; OUT_D]) -> Tensor<OUT_D, T, B> {
        B::reshape(self, new_shape)
    }
}

#[cfg(test)]
mod reshape_test {
    use crate::{backend::cpu::CPU, temp_tensor, tensor::temp::Tensor};

    #[test]
    fn flatten() {
        let a = temp_tensor!(2, 3, 3 => [
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0,
            7.0, 8.0, 9.0,

            10.0, 11.0, 12.0,
            13.0, 14.0, 15.0,
            16.0, 17.0, 18.0
        ]);

        let b: Tensor<_, _, CPU> = a.flatten(None, Some(1));
        let c = temp_tensor!(6, 3 => [
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0,
            7.0, 8.0, 9.0,

            10.0, 11.0, 12.0,
            13.0, 14.0, 15.0,
            16.0, 17.0, 18.0
        ]);
        assert!(b == c);

        let b: Tensor<_, _, CPU> = a.flatten(Some(1), Some(2));
        let c = temp_tensor!(2, 9 => [
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0,
            7.0, 8.0, 9.0,

            10.0, 11.0, 12.0,
            13.0, 14.0, 15.0,
            16.0, 17.0, 18.0
        ]);
        assert!(b == c);

        let b: Tensor<_, _, CPU> = a.flatten(None, None);
        let c = temp_tensor!(18 => [
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0,
            7.0, 8.0, 9.0,

            10.0, 11.0, 12.0,
            13.0, 14.0, 15.0,
            16.0, 17.0, 18.0
        ]);
        assert!(b == c);
    }

    #[test]
    fn reshape() {
        let a: Tensor<_, _, CPU> = temp_tensor!(18 => [
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0,
            7.0, 8.0, 9.0,

            10.0, 11.0, 12.0,
            13.0, 14.0, 15.0,
            16.0, 17.0, 18.0
        ]);

        let b = temp_tensor!(2, 3, 3 => [
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0,
            7.0, 8.0, 9.0,

            10.0, 11.0, 12.0,
            13.0, 14.0, 15.0,
            16.0, 17.0, 18.0
        ]);

        let c = a.reshape(&[2, 3, 3]);

        assert!(b == c);
    }
}
