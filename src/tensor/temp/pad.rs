use crate::{
    backend::tensor::pad::Pad,
    tensor::temp::{datatype::DataType, Tensor},
};

#[derive(Clone)]
pub enum PaddingType<T>
where
    T: DataType,
{
    Zero,
    Const(T),
    Replicate,
}

#[derive(Clone)]
pub enum PaddingSize {
    Same(usize),
    Diff(usize, usize),
}

pub fn pad2d_same_size(
    image_size: (usize, usize),
    kernel_size: (usize, usize),
    strides: (usize, usize),
) -> (PaddingSize, PaddingSize) {
    let height_padding = image_size.0 * (strides.0 - 1) + kernel_size.0 - strides.0;
    let height_padding = if height_padding.is_multiple_of(2) {
        PaddingSize::Same(height_padding / 2)
    } else {
        PaddingSize::Diff(height_padding / 2, height_padding / 2 + 1)
    };

    let width_padding = image_size.1 * (strides.1 - 1) + kernel_size.1 - strides.1;
    let width_padding = if width_padding.is_multiple_of(2) {
        PaddingSize::Same(width_padding / 2)
    } else {
        PaddingSize::Diff(width_padding / 2, width_padding / 2 + 1)
    };

    (height_padding, width_padding)
}

pub fn pad2d_full_size(kernel_size: (usize, usize)) -> (PaddingSize, PaddingSize) {
    let height_padding = PaddingSize::Same(kernel_size.0 - 1);
    let width_padding = PaddingSize::Same(kernel_size.1 - 1);

    (height_padding, width_padding)
}

pub fn pad2d_output_size(
    input_shape: &[usize; 4],
    padding_sizes: (PaddingSize, PaddingSize),
) -> [usize; 4] {
    let &[b, h, w, c] = input_shape;
    let (top, bottom) = match padding_sizes.0 {
        PaddingSize::Same(p) => (p, p),
        PaddingSize::Diff(t, b) => (t, b),
    };

    let (left, right) = match padding_sizes.1 {
        PaddingSize::Same(p) => (p, p),
        PaddingSize::Diff(l, r) => (l, r),
    };

    [b, h + top + bottom, w + left + right, c]
}

impl<T, B> Tensor<4, T, B>
where
    T: DataType,
    B: Pad,
{
    // Add padding to the matrix
    // expect padding_sizes (height_padding, width_padding)
    // the padding_size is the size for one side
    pub fn pad2d(
        &self,
        padding_sizes: (PaddingSize, PaddingSize),
        padding_type: PaddingType<T>,
    ) -> Tensor<4, T, B> {
        B::pad2d(self, padding_sizes, padding_type)
    }
}

#[cfg(test)]
mod pad_tests {
    use crate::{
        backend::cpu::CPU,
        temp_tensor,
        tensor::temp::{
            pad::{PaddingSize, PaddingType},
            Tensor,
        },
    };

    #[test]
    fn pad() {
        let a = Tensor::<_, _, CPU>::filled(&[1, 3, 3, 3], 1.0);
        let pad_a = a.pad2d(
            (PaddingSize::Same(2), PaddingSize::Same(2)),
            PaddingType::Zero,
        );

        let b = temp_tensor!(1, 7, 7, 3 => [
            0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0,
            0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0,
            0.0,0.0,0.0, 0.0,0.0,0.0, 1.0,1.0,1.0, 1.0,1.0,1.0, 1.0,1.0,1.0, 0.0,0.0,0.0, 0.0,0.0,0.0,
            0.0,0.0,0.0, 0.0,0.0,0.0, 1.0,1.0,1.0, 1.0,1.0,1.0, 1.0,1.0,1.0, 0.0,0.0,0.0, 0.0,0.0,0.0,
            0.0,0.0,0.0, 0.0,0.0,0.0, 1.0,1.0,1.0, 1.0,1.0,1.0, 1.0,1.0,1.0, 0.0,0.0,0.0, 0.0,0.0,0.0,
            0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0,
            0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0
        ]);

        assert!(pad_a == b);
    }
}
