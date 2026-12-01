use burn::tensor::{Device, Tensor};
use oxygpt_core::SmokeConfig;

fn check_step(device: Device) {
    let config = SmokeConfig::parse(include_str!("../../../configs/smoke.toml")).unwrap();
    let device = device.autodiff();
    let x = Tensor::<1>::from_floats([1.0, -2.0], &device).require_grad();
    let loss = x.clone().square().sum();
    assert_eq!(loss.clone().into_scalar::<f32>(), 5.0);
    let grad = x.grad(&loss.backward()).unwrap();
    assert_eq!(
        grad.clone().into_data().try_to_vec::<f32>().unwrap(),
        [2.0, -4.0]
    );
    let updated = x.inner() - grad * config.learning_rate();
    assert_eq!(
        updated.clone().into_data().try_to_vec::<f32>().unwrap(),
        [0.5, -1.0]
    );
    assert_eq!(updated.square().sum().into_scalar::<f32>(), 1.25);
}

#[test]
fn cpu_step() {
    check_step(Device::flex());
}

#[cfg(feature = "gpu")]
#[test]
fn discrete_gpu_step() {
    check_step(Device::wgpu(burn::tensor::DeviceKind::DiscreteGpu(0)));
}
