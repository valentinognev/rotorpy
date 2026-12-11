#include <cmath>
#include <functional>

#include <gazebo/common/Events.hh>
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <ignition/math/Vector3.hh>
#include <sdf/Element.hh>

namespace gazebo {

class HomingTargetVelocityPlugin final : public ModelPlugin {
 public:
  void Load(physics::ModelPtr model, sdf::ElementPtr sdf) override {
    if (!model || !sdf || !sdf->HasElement("velocity_x_m_s") ||
        !sdf->HasElement("velocity_y_m_s")) {
      gzerr << "Homing target velocity plugin requires a model and both velocity parameters\n";
      return;
    }

    model_ = model;
    link_ = model_->GetLink("link");
    if (!link_) {
      gzerr << "Homing target velocity plugin requires the model link named 'link'\n";
      return;
    }
    initial_pose_ = model_->WorldPose();
    start_time_ = model_->GetWorld()->SimTime();

    velocity_x_m_s_ = sdf->Get<double>("velocity_x_m_s");
    velocity_y_m_s_ = sdf->Get<double>("velocity_y_m_s");
    if (!std::isfinite(velocity_x_m_s_) || !std::isfinite(velocity_y_m_s_)) {
      gzerr << "Homing target velocity components must be finite\n";
      return;
    }

    update_connection_ = event::Events::ConnectWorldUpdateBegin(
        std::bind(&HomingTargetVelocityPlugin::OnUpdate, this, std::placeholders::_1));
  }

 private:
  void OnUpdate(const common::UpdateInfo &info) {
    const double elapsed_s = (info.simTime - start_time_).Double();
    ignition::math::Vector3d position = initial_pose_.Pos();
    position.X() += velocity_x_m_s_ * elapsed_s;
    position.Y() += velocity_y_m_s_ * elapsed_s;
    model_->SetWorldPose(ignition::math::Pose3d(position, initial_pose_.Rot()));
    link_->SetLinearVel(ignition::math::Vector3d(velocity_x_m_s_, velocity_y_m_s_, 0.0));
    link_->SetAngularVel(ignition::math::Vector3d::Zero);
  }

  physics::ModelPtr model_;
  physics::LinkPtr link_;
  ignition::math::Pose3d initial_pose_;
  common::Time start_time_;
  double velocity_x_m_s_{0.0};
  double velocity_y_m_s_{0.0};
  event::ConnectionPtr update_connection_;
};

GZ_REGISTER_MODEL_PLUGIN(HomingTargetVelocityPlugin)

}  // namespace gazebo
