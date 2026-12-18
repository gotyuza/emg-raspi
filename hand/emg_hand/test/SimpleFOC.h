// 試験用：SimpleFOC の代わり（指の簡易物理モデル付き）。実機の挙動とは一致しない（ロジック確認用）
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <stdio.h>
#define HAL_OPAMP_MODULE_ENABLED
#define F(x) x
#define _2PI 6.2831853f
#define _1_SQRT3 0.57735f
#define NOT_SET -12345.0f
template<class T> T constrain(T x, T a, T b){return x<a?a:(x>b?b:x);}
unsigned long millis(); unsigned long micros(); void delay(int);
extern double g_t;   // 秒
struct SerialT{
  void begin(long){} int available(); int read(); int availableForWrite(){return 100000;}
  void write(const uint8_t*b,int n){ fwrite(b,1,n,stdout); }
  void print(const char*s){ if(echo) fputs(s,stdout);} void print(char c){ if(echo) putchar(c);} void print(int v){ if(echo) printf("%d",v);} void print(long v){ if(echo) printf("%ld",v);}
  void print(unsigned long v){ if(echo) printf("%lu",v);} void print(unsigned int v){ if(echo) printf("%u",v);} void print(double v,int d=2){ if(echo) printf("%.*f",d,v);} void print(float v,int d=2){ if(echo) printf("%.*f",d,v);}
  template<class T> void println(T x){ print(x); if(echo) putchar('\n'); } void println(float v,int d){ print(v,d); if(echo) putchar('\n'); } void println(){ if(echo) putchar('\n'); }
  bool echo=true;
};
extern SerialT Serial;
struct SimpleFOCDebugT{ static void enable(SerialT*){} }; typedef SimpleFOCDebugT SimpleFOCDebug;
enum class Direction{CW,CCW,UNKNOWN}; enum class TorqueControlType{estimated_current}; enum class MotionControlType{torque,velocity,angle};
struct PhaseCurrent_s{float a,b,c;}; struct DQ{float q,d;}; struct Params{};
struct BLDCDriver6PWM{ BLDCDriver6PWM(int,int,int,int,int,int){} float voltage_power_supply,voltage_limit; long pwm_frequency; int init(){return 1;} };
float sim_current();
struct LowsideCurrentSense{ LowsideCurrentSense(float,float,int,int,int){} void linkDriver(BLDCDriver6PWM*){} bool skip_align; int init(){return 1;}
  PhaseCurrent_s getPhaseCurrents(){ float i=sim_current(); return {i,-i/2,-i/2}; } Params* params=nullptr; };
float _readADCVoltageLowSide(int, Params*);
struct PIDT{ float P,I,D,output_ramp; float integ=0; void reset(){integ=0;} };
struct LPFT{ float Tf; };
// ---- 指の物理（握る向き = TRUE_SIGN × モーター角度）----
extern float TRUE_SIGN, END_DEG, OBJ_DEG, SPR0_A, SPR1_A, FRIC_A;
struct BLDCMotor{
  BLDCMotor(int,float,float,float){}
  float target=0, shaft_angle=0, shaft_velocity=0, current_sp=0, voltage_sensor_align, zero_electric_angle, voltage_limit, current_limit=0.8f, velocity_limit, feed_forward_velocity=0;
  Direction sensor_direction; bool enabled=false, pp_check_result=true; DQ voltage{0,0};
  TorqueControlType torque_controller; MotionControlType controller=MotionControlType::torque; PIDT PID_velocity; LPFT LPF_velocity; PIDT P_angle;
  double ang=0.4/57.3, vel=0, t_last=0;   // 実角度（モーター）
  void linkSensor(void*){} void linkDriver(void*){} void init(){} void enable(){enabled=true;} void disable(){enabled=false; current_sp=0;}
  int initFOC(){ // 位置合わせで少し動く
    ang += 5.0/57.3; step_phys(0.7); return 1; }
  float shaftAngle(){ return (float)ang; }
  void updateMotionControlType(MotionControlType m){ controller=m; target=0; }
  void updateCurrentLimit(float a){ current_limit=a; }
  void loopFOC(){}
  void move(){
    double dt = g_t - t_last; if (dt<=0) return; if (dt>0.01) dt=0.01;
    if (controller==MotionControlType::velocity){ float e=target-shaft_velocity; PID_velocity.integ=constrain(PID_velocity.integ+PID_velocity.I*e*(float)dt,-current_limit,current_limit);
      current_sp=constrain(PID_velocity.P*e+PID_velocity.integ,-current_limit,current_limit); }
    else current_sp=constrain(target,-current_limit,current_limit);
    voltage.q=current_sp*2.565f;
    step_phys(dt);
  }
  void step_phys(double dt){
    // 握る向きの座標 g [deg]
    int n = (int)(dt/1e-4)+1; double h=dt/n;
    for(int k=0;k<n;k++){
      double g = TRUE_SIGN*ang*57.2958;
      double im = enabled ? TRUE_SIGN*current_sp : 0;                 // 握る向きの電流
      double spr = SPR0_A + SPR1_A * (g/END_DEG);                      // ばね（電流換算、伸展向き）
      double gv = TRUE_SIGN*vel;
      double drive = im - spr;
      double fr = FRIC_A;
      double a;
      if (fabs(gv) < 1e-3 && fabs(drive) <= fr) { a=0; vel=0; }
      else a = (drive - (gv>0?fr:-fr)) * 400.0;                       // 加速度 [rad/s^2 / A]
      vel += TRUE_SIGN*a*h; ang += vel*h;
      g = TRUE_SIGN*ang*57.2958;
      double wall = (OBJ_DEG>0 && OBJ_DEG<END_DEG) ? OBJ_DEG : END_DEG;
      if (g > wall){ ang = TRUE_SIGN*wall/57.2958; vel=0; }
      if (g < 0){ ang = 0; vel=0; }
    }
    t_last = g_t; shaft_angle=(float)ang; shaft_velocity=(float)vel;
  }
};
enum {A_PHASE_UH,A_PHASE_UL,A_PHASE_VH,A_PHASE_VL,A_PHASE_WH,A_PHASE_WL,A_OP1_OUT,A_OP2_OUT,A_OP3_OUT,A_VBUS,A_TEMPERATURE};
