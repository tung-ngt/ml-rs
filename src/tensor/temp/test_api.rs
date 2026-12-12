use crate::{
    backend::{cpu::CPU, rocm::ROCm},
    tensor::temp::Tensor,
};

#[allow(unused)]
fn test() {
    let a = Tensor::<2, f32, ROCm>::matrix_ones(2, 2);

    let b = Tensor::<2, f32, CPU>::matrix_ones(2, 2);
    let c = Tensor::<2, f32, CPU>::matrix_ones(2, 2);
    let d = Tensor::<2, i32, CPU>::matrix_ones(2, 2);
    let e = Tensor::<2, i16, CPU>::matrix_ones(2, 2);
    //a.add(&c);
    //b.add(&c);

    let b_rocm = b.to(&a.device.clone());

    &a + &b_rocm;

    //
    c.add(&d.cast_lossy());
    c.add(&e.cast());

    let default_matrix = Tensor::<2, f32, CPU>::default(&[2, 2]);
}
