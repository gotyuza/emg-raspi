#include "main.cpp"
double g_t=0; SerialT Serial; static unsigned char in[200000]; static int in_n=0,in_r=0;
int SerialT::available(){ return in_r<in_n; } int SerialT::read(){ return in[in_r++]; }
static bool g_auto=false; unsigned long millis(){ if(g_auto) g_t+=2e-5; return (unsigned long)(g_t*1000); } unsigned long micros(){ if(g_auto) g_t+=2e-5; return (unsigned long)(g_t*1e6); } void delay(int){}
float TRUE_SIGN=-1, END_DEG=280, OBJ_DEG=0, SPR0_A=0.10f, SPR1_A=0.30f, FRIC_A=0.05f;
float _readADCVoltageLowSide(int ch, Params*){ return ch==A_VBUS ? 12.0f/((169.0f+18.0f)/18.0f) : 1.2f; }
float sim_current(){ return fabsf(motor.current_sp) * (motor.enabled?1:0); }
void G431Tim4Encoder::update(){ motor.step_phys(g_t-motor.t_last); }
// ---- 入力 ----
static uint8_t seq=0; static uint8_t crc8(const uint8_t*d,int n){uint8_t c=0;for(int i=0;i<n;i++){c^=d[i];for(int k=0;k<8;k++)c=(c&0x80)?(uint8_t)((c<<1)^7):(uint8_t)(c<<1);}return c;}
void frame(int mode,int v2){ uint8_t b[14]; b[0]=0xAA;b[1]=seq++;b[2]=mode; int16_t c[5]={0,(int16_t)v2,0,0,0}; for(int i=0;i<5;i++){b[3+2*i]=c[i]&0xFF;b[4+2*i]=(c[i]>>8)&0xFF;} b[13]=crc8(b+1,12); for(int i=0;i<14;i++) in[in_n++]=b[i]; }
void text(const char*s){ while(*s) in[in_n++]=*s++; }
// 1 ループ = 100µs
void tick(){ g_t+=1e-4; loop(); }
// 指定秒、20ms ごとにフレームを送りながら回す（send=false なら送らない）
void run(double sec,int mode,int v,bool send=true){ double t_end=g_t+sec, nxt=g_t; while(g_t<t_end){ if(send && g_t>=nxt){ frame(mode,v); nxt+=0.02;} tick(); } }
double gdeg(){ return TRUE_SIGN*motor.ang*57.2958; }
void show(const char*tag){ Serial.echo=true; printf("%-34s t=%6.2f x(board)=%6.1f g(true)=%6.1f c=%5.0f net=%.3f spr=%.3f Igrip=%.3f en=%d fault=%d\n",tag,g_t,posDeg(),gdeg(),g_cEff,g_netNow,g_iSpr,g_sign*motor.current_sp,motor.enabled,g_fault); }
int main(){
  Serial.echo=false; setup(); Serial.echo=true;
  run(0.1,0,0,false); text("F 2\nNET 0.4\nA\n"); g_auto=true; run(0.05,0,0,false); g_auto=false;
  run(1.0,0,0); show("[位置合わせ後]");
  Serial.echo=true; text("CAL\n"); g_auto=true; tick(); g_auto=false; Serial.echo=true;   // CAL は中で回る（このシミュレーションでは時間は loop の外で進まない）
  show("[範囲測定後]");
  printf("期待: sign=%+.0f range≈%.0f-2  K≈ばね %.3f〜%.3f A\n",TRUE_SIGN,END_DEG,SPR0_A,SPR0_A+SPR1_A*(END_DEG-2)/END_DEG);
  Serial.echo=false;
  run(1.0,1,0); show("[指令0]");
  run(0.10,1,500); show("[500 を 0.1s（増え方の途中）]");
  run(3.0,1,500); show("[500 を 3s：空振り→端の手前で止まる]");
  run(1.0,0,0); show("[mode0 1s：脱力]");
  OBJ_DEG=120; run(3.0,1,500); show("[物 120°：500で押す]");
  printf("   → 物に掛かる電流（握る向き）≈ Igrip - ばね(120°) = %.3f （期待 0.4*0.5=0.200）\n", g_sign*motor.current_sp - (SPR0_A+SPR1_A*120/END_DEG));
  run(0.15,1,500,false); show("[途切れ 0.15s：保持]");
  run(0.20,1,500,false); show("[途切れ 0.35s：緩め中(約半分)]");
  run(0.30,1,500,false); show("[途切れ 0.65s：0]");
  run(0.5,1,800); show("[再開 800]");
  run(0.05,0,0); show("[mode0 0.05s：すぐ緩む]");
  OBJ_DEG=0;
  // 速度超過 → 停止 → 脱力で解除
  run(1.0,0,0); run(0.3,1,600); motor.vel=TRUE_SIGN*350*RPM; motor.shaft_velocity=(float)motor.vel; run(0.01,1,600); show("[速度超過]");
  run(0.5,1,600); show("[握ったまま：再開しない]");
  run(0.5,1,0); show("[脱力0.5s：解除]");
  run(0.5,1,300); show("[300]");
  Serial.echo=true; text("S\n"); run(0.01,1,300); 
}
