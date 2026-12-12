pub trait DataType
where
    Self: Copy,
{
}
impl DataType for f32 {}
impl DataType for i32 {}
impl DataType for i16 {}

pub trait Zero {
    const ZERO: Self;
}

impl Zero for f32 {
    const ZERO: Self = 0.0_f32;
}

impl Zero for i32 {
    const ZERO: Self = 0_i32;
}

impl Zero for i16 {
    const ZERO: Self = 0_i16;
}

pub trait One {
    const ONE: Self;
}

impl One for f32 {
    const ONE: Self = 1.0_f32;
}

impl One for i32 {
    const ONE: Self = 1_i32;
}

impl One for i16 {
    const ONE: Self = 1_i16;
}

pub trait FromDataType<InType>
where
    InType: DataType,
    Self: DataType,
{
    fn from(value: InType) -> Self;
}

pub trait LossyFromDataType<InType>
where
    InType: DataType,
    Self: DataType,
{
    fn lossy_from(value: InType) -> Self;
}

impl LossyFromDataType<i32> for f32 {
    fn lossy_from(value: i32) -> Self {
        value as f32
    }
}

impl<InType, OutType> FromDataType<InType> for OutType
where
    InType: DataType,
    OutType: DataType + From<InType>,
{
    fn from(value: InType) -> Self {
        value.into()
    }
}
