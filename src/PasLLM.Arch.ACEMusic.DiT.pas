(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                         Version see PasLLM.Version.inc                     *
 ******************************************************************************
 *                                   License                                  *
 *============================================================================*
 *                                                                            *
 * It is dual-licensed under the terms of the AGPL 3.0 license and            *
 * a commercial license for proprietary use. See the license.txt file in the  *
 * project root for details.                                                  *
 *                                                                            *
 ******************************************************************************
 *                               AGPL 3.0 license                             *
 *============================================================================*
 *                                                                            *
 * PasLLM - A LLM interference engine                                         *
 * Copyright (C) 2025-2025, Benjamin Rosseaux (benjamin@rosseaux.com)         *
 *                                                                            *
 *  This program is free software: you can redistribute it and/or modify      *
 *  it under the terms of the GNU Affero General Public License as published  *
 *  by the Free Software Foundation, either version 3 of the License, or      *
 *  (at your option) any later version.                                       *
 *                                                                            *
 *  This program is distributed in the hope that it will be useful,           *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of            *
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             *
 *  GNU Affero General Public License for more details.                       *
 *                                                                            *
 *  You should have received a copy of the GNU Affero General Public License  *
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.    *
 *                                                                            *
 ******************************************************************************
 *                              Commercial license                            *
 *============================================================================*
 *                                                                            *
 * Contact the author (benjamin@rosseaux.com) for details, as it is custom    *
 * for every use case.                                                        *
 *                                                                            *
 ******************************************************************************
 *                  General guidelines for code contributors                  *
 *============================================================================*
 *                                                                            *
 * 1. Make sure you are legally allowed to make a contribution under the same *
 *    license(s).                                                             *
 * 2. The license headers goes at the top of each source file, with           *
 *    appropriate copyright notice.                                           *
 * 3. After a pull request, check the status of your pull request on          *
      http://github.com/BeRo1985/PasLLM                                       *
 * 4. Write code, which is compatible with Delphi >=11.2 and FreePascal       *
 *    >= 3.3.1                                                                *
 * 5. Don't use Delphi-only, FreePascal-only or Lazarus-only libraries/units, *
 *    but if needed, make it out-ifdef-able.                                  *
 * 6. No use of third-party libraries/units as possible, but if needed, make  *
 *    it out-ifdef-able.                                                      *
 * 7. Try to use const when possible.                                         *
 * 8. Make sure to comment out writeln, used while debugging.                 *
 * 9. Make sure the code compiles on 32-bit and 64-bit platforms (x86-32,     *
 *    x86-64, ARM, ARM64, etc.).                                              *
 * 10. Make sure the code runs on platforms with weak and strong memory       *
 *     models without any issues.                                             *
 *                                                                            *
 ******************************************************************************)
unit PasLLM.Arch.ACEMusic.DiT;
{$i PasLLM.inc}

// The flow transformer conditions latent audio on two text towers, a time token and music codes.
interface

uses Classes,SysUtils,PasMP,PasLLM.Types,PasLLM.Backend.GPU,PasLLM.Language.Tokenizer,
     PasLLM.Arch.ACEMusic.Weights,PasLLM.Arch.ACEMusic.Device;

// The solver determines the velocity evaluations for each integration interval.
type TPasLLMFlashSolver=(Midpoint,Euler,AB3);
     // Progress counts completed intervals, including the final endpoint.
     TPasLLMFlashStep=procedure(const aStep,aCount:TPasLLMInt32) of object;

     // One flow instance keeps the text prefix, solver vectors and overlap on the selected device.
     { TPasLLMFlashFlow }
     TPasLLMFlashFlow=class(TPasLLMFlashDevice)
      private
       fPrompt:TPasLLMGPUBuffer;
       fLyrics:TPasLLMGPUBuffer;
       fPrefix:TPasLLMGPUBuffer;
       fFeatures:TPasLLMGPUBuffer;
       fMusic:TPasLLMGPUBuffer;
       fNoise:TPasLLMGPUBuffer;
       fReference:TPasLLMGPUBuffer;
       fSilence:TPasLLMGPUBuffer;
       fState:TPasLLMGPUBuffer;
       fOutput:TPasLLMGPUBuffer;
       fPromptRows:TPasLLMInt32;
       fLyricRows:TPasLLMInt32;
       fStart:TPasLLMInt32;
       fFrames:TPasLLMInt32;
       fPadded:TPasLLMInt32;
       fLocked:TPasLLMInt32;
       fRedo:TPasLLMInt32;
       fDT:TPasLLMFloat;
       // The three invariant projections are recorded once per window.
       procedure Prepare(const aCodes:TPasLLMInt32DynamicArray;const aSeed:TPasLLMUInt64;const aWhole:boolean);
       // One dispatch applies a solver operation to all channels.
       procedure Step(const aMode:TPasLLMInt32;const aTime:TPasLLMFloat;
                      const aFirst,aPrevious,aOlder,aState,aTarget:TPasLLMGPUBuffer);
       // One velocity evaluation reads only the prefix and current solver state.
       procedure Velocity(const aInput,aOutput:TPasLLMGPUBuffer;const aTime:TPasLLMFloat);
      public
       // The output convolution is transposed once when the checkpoint opens.
       constructor Create(const aGPU:TPasLLMBackendGPU;const aWeights:TPasLLMFlashWeights;
                          const aOutput:TPasLLMFloatDynamicArray); reintroduce;
       // The device buffers belong to the inherited workspace.
       destructor Destroy; override;
       // Text vectors are returned to the host only for explicit encoder requests.
       function Encode(const aName:string;const aIDs:TPasLLMInt32DynamicArray;
                       const aLyrics,aRead:boolean):TPasLLMFloatDynamicArray;
       // An empty pair selects the two resident encoder results.
       procedure Condition(const aPrompt,aLyrics:TPasLLMFloatDynamicArray);
       // A window can reuse the tail of the preceding device state.
       function Generate(const aCodes:TPasLLMInt32DynamicArray;const aReference:TPasLLMFloatDynamicArray;
                         const aSeed:TPasLLMUInt64;const aSteps,aRedo:TPasLLMInt32;const aSolver:TPasLLMFlashSolver;
                         const aWhole,aContinue:boolean;const aProgress:TPasLLMFlashStep):TPasLLMFloatDynamicArray;
       property State:TPasLLMGPUBuffer read fState;
     end;

     // The two text encodings remain constant across all acoustic windows of a song.
     { TPasLLMFlashDiT }
     TPasLLMFlashDiT=class
      private
       fDevice:TPasLLMFlashFlow;
       fWeights:TPasLLMFlashWeights;
       fTokenizer:TPasLLMLanguageTokenizer;
       fPrefix:TPasLLMFloatDynamicArray;
       fStatic:TPasLLMFloatDynamicArray;
       fMusic:TPasLLMFloatDynamicArray;
       fOutput:TPasLLMFloatDynamicArray;
       fBias:TPasLLMFloatDynamicArray;
       fFrames:TPasLLMInt32;
       fStep:TPasLLMFlashStep;
       function Attention(const aPrefix:string;const aHidden:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32;
                          const aCausal:boolean;out aQueries:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
       procedure Refine(const aPrefix:string;const aQueries:TPasLLMFloatDynamicArray;
                        var aMixed:TPasLLMFloatDynamicArray;
                        const aHeadWidth,aStart:TPasLLMInt32);
       function Tower(const aName:string;const aInput:TPasLLMFloatDynamicArray;
                      const aStart:TPasLLMInt32):TPasLLMFloatDynamicArray;
       procedure Prepare(const aCodes:TPasLLMInt32DynamicArray;const aSource:TPasLLMFloatDynamicArray);
       function Velocity(const aInput:TPasLLMFloatDynamicArray;const aTime:TPasLLMFloat):TPasLLMFloatDynamicArray;
      public
       constructor Create(const aDirectory:string;const aPool:TPasMP;const aBackend:TPasLLMBackendGPU);
       destructor Destroy; override;
       function Encode(const aText:TPasLLMUTF8String;const aLyrics:boolean):TPasLLMFloatDynamicArray;
       // Direct song rendering retains both encoder outputs on the device.
       procedure ConditionText(const aPrompt,aLyrics:TPasLLMUTF8String);
       procedure Condition(const aPrompt,aLyrics:TPasLLMFloatDynamicArray);
       function Generate(const aCodes:TPasLLMInt32DynamicArray;const aReference:TPasLLMFloatDynamicArray;
                         const aSeed:TPasLLMUInt64;const aSteps,aRedo:TPasLLMInt32;const aSolver:TPasLLMFlashSolver;
                         const aWhole:boolean;const aContinue:boolean=false):TPasLLMFloatDynamicArray;
       property Device:TPasLLMFlashFlow read fDevice;
       property OnStep:TPasLLMFlashStep read fStep write fStep;
     end;

// A seed fixes the frame-major Gaussian input to the flow solver.
function FlashNoise(const aFrames:TPasLLMInt32;const aSeed:TPasLLMUInt64):TPasLLMFloatDynamicArray;

implementation

uses Math,PasLLM.Arch.QwenHybrid,PasLLM.Arch.Language,PasLLM.Arch.HTDemucs.Matrix;

// Inverse error function on (-1,1) using the two polynomial ranges of Giles.
function Normal(const aBits:TPasLLMUInt32):TPasLLMFloat;
// The two coefficient tables cover the center and tails of the inverse error function.
const Upper:TPasLLMFloat=0.9999999403953552;
      Near:array[0..8] of TPasLLMFloat=(2.81022636e-8,3.43273939e-7,-3.5233877e-6,-4.39150654e-6,
                                      0.00021858087,-0.00125372503,-0.00417768164,0.246640727,1.50140941);
      Far:array[0..8] of TPasLLMFloat=(-0.000200214257,0.000100950558,0.00134934322,-0.00367342844,
                                     0.00573950773,-0.0076224613,0.00943887047,1.00167406,2.83297682);
var Value,W,P:TPasLLMFloat;
    Index:TPasLLMInt32;
begin
 Value:=TPasLLMFloat(aBits)*(1.0/4294967296.0);
 Value:=(min(Value,Upper)*2.0)-Upper;
 W:=-ln((1.0-Value)*(1.0+Value));
 P:=0.0;
 if W<5.0 then begin
  W:=W-2.5;
  for Index:=0 to 8 do begin
   P:=(P*W)+Near[Index];
  end;
 end else begin
  W:=sqrt(W)-3.0;
  for Index:=0 to 8 do begin
   P:=(P*W)+Far[Index];
  end;
 end;
 result:=(P*Value)*sqrt(2.0);
end;

// Threefry2x32 writes the two counter halves into separate contiguous planes.
function FlashNoise(const aFrames:TPasLLMInt32;const aSeed:TPasLLMUInt64):TPasLLMFloatDynamicArray;
// Each pair of rounds uses the next rotation in the eight-entry schedule.
const Rotations:array[0..7] of TPasLLMInt32=(13,15,26,6,17,29,16,24);
var Key:array[0..2] of TPasLLMUInt32;
    Left,Right:TPasLLMUInt32;
    Index,Block,RoundIndex,Shift,Half:TPasLLMInt32;
begin
 if (aFrames<1) or (aFrames>15000) then begin
  raise ERangeError.Create('Invalid Flash noise length');
 end;
 Key[0]:=TPasLLMUInt32(aSeed shr 32);
 Key[1]:=TPasLLMUInt32(aSeed);
 Key[2]:=(Key[0] xor Key[1]) xor $1bd11bda;

 // The two counters are separated by half the number of scalar outputs.
 Half:=aFrames*64;
 result:=nil;
 SetLength(result,Half*2);
 for Index:=0 to Half-1 do begin
  Left:=Key[0]+TPasLLMUInt32(Index);
  Right:=Key[1]+TPasLLMUInt32(Index+Half);
  for Block:=0 to 4 do begin
   for RoundIndex:=0 to 3 do begin
    Shift:=Rotations[((Block and 1)*4)+RoundIndex];
    inc(Left,Right);
    Right:=Left xor ((Right shl Shift) or (Right shr (32-Shift)));
   end;
   inc(Left,Key[(Block+1) mod 3]);
   inc(Right,Key[(Block+2) mod 3]+TPasLLMUInt32(Block+1));
  end;
  result[Index]:=Normal(Left);
  result[Index+Half]:=Normal(Right);
 end;
end;

// Row reversal changes the direction of a recurrent layer without reversing its channels.
procedure ReverseRows(var aData:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32);
var Left,Right:TPasLLMSizeInt;
    Row:TPasLLMFloatDynamicArray;
begin
 SetLength(Row,aWidth);
 Left:=0;
 Right:=length(aData)-aWidth;
 while Left<Right do begin
  Move(aData[Left],Row[0],aWidth*4);
  Move(aData[Right],aData[Left],aWidth*4);
  Move(Row[0],aData[Right],aWidth*4);
  inc(Left,aWidth);
  dec(Right,aWidth);
 end;
end;

// Only the first quarter of each 256-dimensional head is rotated.
procedure Rotate(var aData:TPasLLMFloatDynamicArray;const aHeads:TPasLLMInt32);
var Row,Pair,Head,Base:TPasLLMInt32;
    Angle,Sine,Cosine,Left,Right:TPasLLMFloat;
begin
 for Pair:=0 to 31 do begin
  for Row:=0 to (length(aData) div (aHeads*256))-1 do begin
   Angle:=Row*power(10000000.0,(-1.0*Pair)/32.0);
   Sine:=sin(Angle);
   Cosine:=cos(Angle);
   for Head:=0 to aHeads-1 do begin
    Base:=(((Row*aHeads)+Head)*256)+Pair;
    Left:=aData[Base];
    Right:=aData[Base+32];
    aData[Base]:=(Left*Cosine)-(Right*Sine);
    aData[Base+32]:=(Right*Cosine)+(Left*Sine);
   end;
  end;
 end;
end;

{ TPasLLMFlashFlow }

// A device-side matrix represents the pointwise convolution in projection order.
constructor TPasLLMFlashFlow.Create(const aGPU:TPasLLMBackendGPU;const aWeights:TPasLLMFlashWeights;
                                    const aOutput:TPasLLMFloatDynamicArray);
begin
 inherited Create(aGPU,aWeights);
 fContext.Lock.Acquire;
 try
  fOutput:=ConstantBuffer('transposed',length(aOutput),false,pointer(aOutput));
 finally
  fContext.Lock.Release;
 end;
end;

// All allocations are registered in the shared workspace.
destructor TPasLLMFlashFlow.Destroy;
begin
 inherited Destroy;
end;

// The final encoder norm writes one retained result for each text tower.
function TPasLLMFlashFlow.Encode(const aName:string;const aIDs:TPasLLMInt32DynamicArray;
                                const aLyrics,aRead:boolean):TPasLLMFloatDynamicArray;
var Output:TPasLLMGPUBuffer;
    Count:TPasLLMInt32;
    Submit:boolean;
begin

 // The embeddings and every subsequent layer share one command sequence.
 result:=nil;
 Count:=length(aIDs)*1024;
 if Count=0 then begin
  raise EArgumentException.Create('Empty Flash text sequence');
 end;
 fContext.Lock.Acquire;
 try
  Reserve(length(aIDs),1024);
  Output:=Buffer(aName,Count);
  Submit:=false;
  fGPU.BeginKernelBatch;
  try
   Embed(aName+'embed_tokens.weight',aIDs,248320,1024,fHidden);
   Tower(aName,-1);
   fGPU.RecordCopy(fHidden,Output,0,0,Count*4);
   Submit:=true;
  finally
   Finish(Submit);
  end;

  // Direct encoder calls expose the final tensor for comparison.
  if aLyrics then begin
   fLyrics:=Output;
   fLyricRows:=length(aIDs);
  end else begin
   fPrompt:=Output;
   fPromptRows:=length(aIDs);
  end;
  if aRead then begin
   result:=Read(Output,Count);
  end;
 finally
  fContext.Lock.Release;
 end;

end;

// The prefix contains both projected sequences followed by the null vocal token.
procedure TPasLLMFlashFlow.Condition(const aPrompt,aLyrics:TPasLLMFloatDynamicArray);
var Projected,Token:TPasLLMGPUBuffer;
    Submit:boolean;
begin
 fContext.Lock.Acquire;
 try

  // Host-provided conditions may differ from the last encoder result.
  if assigned(aPrompt) or assigned(aLyrics) then begin
   if ((length(aPrompt) mod 1024)<>0) or ((length(aLyrics) mod 1024)<>0) then begin
    raise EArgumentException.Create('Invalid Flash condition width');
   end;
   fPromptRows:=length(aPrompt) div 1024;
   fLyricRows:=length(aLyrics) div 1024;
   fPrompt:=Buffer('prompt_encoder.',length(aPrompt));
   fLyrics:=Buffer('lyrics_encoder.',length(aLyrics));
   fContext.WriteBuffer(fPrompt,0,pointer(aPrompt),length(aPrompt)*4);
   fContext.WriteBuffer(fLyrics,0,pointer(aLyrics),length(aLyrics)*4);
  end;
  if (fPromptRows<1) or (fLyricRows<1) then begin
   raise EArgumentException.Create('Missing Flash text features');
  end;

  // The solver appends its time token immediately before the audio rows.
  fStart:=(fPromptRows+fLyricRows)+2;
  fPrefix:=Buffer('prefix',(fStart-1)*2048);
  Projected:=Buffer('condition',max(fPromptRows,fLyricRows)*2048);
  Token:=ConstantBuffer('model.vocal_ref_encoder.null_token',2048);
  Submit:=false;
  fGPU.BeginKernelBatch;
  try
   Project('model.prompt_proj',fPrompt,Projected,fPromptRows,1024,2048,true);
   fGPU.RecordCopy(Projected,fPrefix,0,0,fPromptRows*8192);
   Project('model.lyric_proj',fLyrics,Projected,fLyricRows,1024,2048,true);
   fGPU.RecordCopy(Projected,fPrefix,0,fPromptRows*8192,fLyricRows*8192);
   fGPU.RecordCopy(Token,fPrefix,0,(fStart-2)*8192,8192);
   Submit:=true;
  finally
   Finish(Submit);
  end;
 finally
  fContext.Lock.Release;
 end;
end;

// The initial random field and time-independent features stay unchanged across solver steps.
procedure TPasLLMFlashFlow.Prepare(const aCodes:TPasLLMInt32DynamicArray;const aSeed:TPasLLMUInt64;
                                  const aWhole:boolean);
var Source,Projected,Tokens:TPasLLMGPUBuffer;
    Half:TPasLLMInt32;
begin

 // A streaming window always takes its samples from the same counter range.
 if aWhole then begin
  Half:=fFrames*64;
 end else begin
  Half:=768*64;
 end;
 fNoise:=Buffer('noise',max(Half*2,fPadded*128));
 RecordPass('flashnoise',[fNoise],['highKey','lowKey','halfCount'],
            [TPasLLMUInt32(aSeed shr 32),TPasLLMUInt32(aSeed),Half],(Half+255) div 256);
 fGPU.RecordCopy(fNoise,fState,0,0,fFrames*512);

 // The silence sequence wraps once for long recordings.
 fSilence:=ConstantBuffer('silence_latents',10000*128);
 Source:=Buffer('source',fPadded*128);
 fGPU.RecordCopy(fSilence,Source,0,0,min(fPadded,10000)*512);
 if fPadded>10000 then begin
  fGPU.RecordCopy(fSilence,Source,0,10000*512,(fPadded-10000)*512);
 end;
 if fPadded>fFrames then begin
  fGPU.RecordCopy(Source,fState,fFrames*512,fFrames*512,512);
 end;

 // The first quarter of each row is reserved for the time-dependent target.
 Projected:=Buffer('projected',fPadded*2048);
 fFeatures:=Buffer('features',fPadded*8192);
 Project('model.src_proj',Source,Projected,fPadded,128,2048,true);
 RecordPass('flashfeatures',[Projected,ConstantBuffer('model.embeddings.mask_embed.weight',4096),
                             ConstantBuffer('model.embeddings.time_embed.weight',4096*2048),fFeatures],
            ['frames'],[fFrames],8,fPadded);
 fMusic:=Buffer('music',fPadded*2048);
 Tokens:=Buffer('tokens',fPadded*512);
 Embed('model.embeddings.ace_music_token_embed.weight',aCodes,32768,512,Tokens);
 Project('model.embeddings.ace_music_token_proj',Tokens,fMusic,fPadded,512,2048);

end;

// Time, prefix constraints and integration share a single set of scalar parameters.
procedure TPasLLMFlashFlow.Step(const aMode:TPasLLMInt32;const aTime:TPasLLMFloat;
                               const aFirst,aPrevious,aOlder,aState,aTarget:TPasLLMGPUBuffer);
var Rows:TPasLLMInt32;
begin
 Rows:=fPadded;
 if aMode=0 then begin
  Rows:=2;
 end;
 RecordPass('flashstep',[fNoise,fSilence,fReference,aFirst,aPrevious,aOlder,aState,aTarget],
            ['mode','frames','locked','redo','timeBits','dtBits'],
            [aMode,fFrames,fLocked,fRedo,PPasLLMUInt32(@aTime)^,PPasLLMUInt32(@fDT)^],Rows);
end;

// Each velocity field reads one solver vector and emits the same number of latent channels.
procedure TPasLLMFlashFlow.Velocity(const aInput,aOutput:TPasLLMGPUBuffer;const aTime:TPasLLMFloat);
var Temp,Target,Audio:TPasLLMGPUBuffer;
begin

 // The text prefix is identical for every evaluation.
 Temp:=Buffer('temporary',max(fPadded*128,2048));
 Target:=Buffer('projected',fPadded*2048);
 Audio:=Buffer('audio',fPadded*2048);
 fGPU.RecordCopy(fPrefix,fHidden,0,0,(fStart-1)*8192);
 Step(0,aTime,fNoise,fNoise,fNoise,aInput,Temp);
 Project('model.t_embed.mlp.0',Temp,Target,1,256,2048,true);
 Map(Target,Target,Target,2048,2048,7);
 Project('model.t_embed.mlp.2',Target,Temp,1,2048,2048,true);
 fGPU.RecordCopy(Temp,fHidden,0,(fStart-1)*8192,8192);

 // The target slice reflects the current time and the fixed overlap.
 Step(1,aTime,fNoise,fNoise,fNoise,aInput,Temp);
 Project('model.target_proj',Temp,Target,fPadded,128,2048,true);
 RecordPass('flashfeatures',[Target,Temp,Temp,fFeatures],['dynamicPart'],[1],8,fPadded);
 Project('model.proj_in',fFeatures,Audio,fPadded,8192,2048,true);
 Map(fMusic,fMusic,Audio,fPadded*2048,2048,4);
 fGPU.RecordCopy(Audio,fHidden,0,fStart*8192,fPadded*8192);
 Tower('model.',fStart);

 // Only the audio rows contribute to the flow head.
 fGPU.RecordCopy(fHidden,Target,fStart*8192,0,fPadded*8192);
 Project('model.proj_out',Target,Audio,fPadded,2048,2048,true,fOutput);
 Project('model.flow_head',Audio,aOutput,fPadded,2048,128,true);

end;

// Each interval submits its complete integration step. The three velocity buffers rotate for AB3.
function TPasLLMFlashFlow.Generate(const aCodes:TPasLLMInt32DynamicArray;
                                   const aReference:TPasLLMFloatDynamicArray;const aSeed:TPasLLMUInt64;
                                   const aSteps,aRedo:TPasLLMInt32;const aSolver:TPasLLMFlashSolver;
                                   const aWhole,aContinue:boolean;
                                   const aProgress:TPasLLMFlashStep):TPasLLMFloatDynamicArray;
var Codes:TPasLLMInt32DynamicArray;
    First,Previous,Older,Middle,Second,Temp:TPasLLMGPUBuffer;
    Index,Overlap,Last,Mode:TPasLLMInt32;
    Time:TPasLLMFloat;
    Submit:boolean;
begin

 // The old tail remains valid until initialization of the next window.
 if fStart<2 then begin
  raise EArgumentException.Create('Missing Flash device prefix');
 end;
 Last:=fFrames;
 fFrames:=length(aCodes);
 fPadded:=fFrames+ord(aWhole and odd(fFrames));
 Overlap:=length(aReference) div 128;
 fLocked:=Overlap-aRedo;
 fRedo:=aRedo;
 fDT:=1.0/aSteps;
 Codes:=copy(aCodes);
 SetLength(Codes,fPadded);
 Codes[fPadded-1]:=aCodes[fFrames-1];
 fContext.Lock.Acquire;
 try
  Reserve(fStart+fPadded,2048);
  fReference:=Buffer('reference',max(1,length(aReference)));
  fState:=Buffer('state',15000*128);
  First:=Buffer('first',fPadded*128);
  Previous:=Buffer('previous',fPadded*128);
  Older:=Buffer('older',fPadded*128);
  Middle:=Buffer('middle',fPadded*128);
  Second:=Buffer('second',fPadded*128);
  if (Overlap>0) and (not aContinue) then begin
   fContext.WriteBuffer(fReference,0,pointer(aReference),length(aReference)*4);
  end;

  // A resumed window imports its reference. Consecutive windows copy it on the device.
  Submit:=false;
  fGPU.BeginKernelBatch;
  try
   if aContinue and (Overlap>0) then begin
    if Last<Overlap then begin
     raise EArgumentException.Create('Invalid resident Flash overlap');
    end;
    fGPU.RecordCopy(fState,fReference,(Last-Overlap)*512,0,Overlap*512);
   end;
   Prepare(Codes,aSeed,aWhole);
   Submit:=true;
  finally
   Finish(Submit);
  end;
 finally
  fContext.Lock.Release;
 end;

 // Progress callbacks run outside command recording and the shared context lock.
 for Index:=0 to aSteps-1 do begin
  if assigned(aProgress) then begin
   aProgress(Index,aSteps);
  end;
  Time:=1.0-(Index*fDT);
  fContext.Lock.Acquire;
  try
   Submit:=false;
   fGPU.BeginKernelBatch;
   try
    Velocity(fState,First,Time);
    if (aSolver=TPasLLMFlashSolver.Midpoint) or ((aSolver=TPasLLMFlashSolver.AB3) and (Index=0)) then begin
     Step(2,Time,First,Previous,Older,fState,Middle);
     Velocity(Middle,Second,Time-(0.5*fDT));
     Step(3,Time,Second,Previous,Older,fState,Middle);
    end else begin
     Mode:=3;
     if aSolver=TPasLLMFlashSolver.AB3 then begin
      Mode:=min(5,Index+3);
     end;
     Step(Mode,Time,First,Previous,Older,fState,Middle);
    end;
    if (Index=(aSteps-1)) and (Overlap>0) then begin
     Step(6,Time,First,Previous,Older,fState,Middle);
    end;
    Submit:=true;
   finally
    Finish(Submit);
   end;
  finally
   fContext.Lock.Release;
  end;

  // AB3 retains the original derivative from the midpoint startup interval.
  Temp:=Older;
  Older:=Previous;
  Previous:=First;
  First:=Temp;
 end;

 // The public pause and retake state includes the generated latent rows.
 fContext.Lock.Acquire;
 try
  result:=Read(fState,fFrames*128);
 finally
  fContext.Lock.Release;
 end;
 if assigned(aProgress) then begin
  aProgress(aSteps,aSteps);
 end;

end;

{ TPasLLMFlashDiT }

// The checkpoint supplies the text tokenizer, transformer projections and output convolution.
constructor TPasLLMFlashDiT.Create(const aDirectory:string;const aPool:TPasMP;const aBackend:TPasLLMBackendGPU);
var Path:string;
    Matrix:TPasLLMFloatDynamicArray;
    Row,Column:TPasLLMInt32;
begin
 inherited Create;
 Path:=IncludeTrailingPathDelimiter(aDirectory);
 fWeights:=TPasLLMFlashWeights.Create(Path+'weights.safetensors',aPool,aBackend);
 fTokenizer:=TPasLLMLanguageTokenizer.CreateQwen3(Path+'tokenizer'+PathDelim+'tokenizer.json',248320);

 // The final pointwise convolution is transposed relative to a linear layer.
 Matrix:=fWeights.Vector('model.proj_out.weight',2048*2048);
 SetLength(fOutput,length(Matrix));
 for Row:=0 to 2047 do begin
  for Column:=0 to 2047 do begin
   fOutput[(Column*2048)+Row]:=Matrix[(Row*2048)+Column];
  end;
 end;
 fBias:=fWeights.Vector('model.proj_out.bias',2048);
 if assigned(aBackend) then begin
  fDevice:=TPasLLMFlashFlow.Create(aBackend,fWeights,fOutput);
 end;
end;

// The projection and tokenizer resources belong to this instance.
destructor TPasLLMFlashDiT.Destroy;
begin
 FreeAndNil(fDevice);
 FreeAndNil(fTokenizer);
 FreeAndNil(fWeights);
 inherited Destroy;
end;

// Attention splits the fused query and gate and preserves normalized queries for the refiner.
function TPasLLMFlashDiT.Attention(const aPrefix:string;const aHidden:TPasLLMFloatDynamicArray;
                                   const aWidth:TPasLLMInt32;
                                   const aCausal:boolean;
                                   out aQueries:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Joined,Gate,Keys,Values,Output:TPasLLMFloatDynamicArray;
    Count,Index:TPasLLMInt32;
begin

 // The query projection interleaves query and gate channels within each head.
 Count:=length(aHidden) div aWidth;
 Joined:=fWeights.Affine(aPrefix+'q_proj',aHidden,aWidth,4096,false);
 Keys:=fWeights.Affine(aPrefix+'k_proj',aHidden,aWidth,512,false);
 Values:=fWeights.Affine(aPrefix+'v_proj',aHidden,aWidth,512,false);
 SetLength(aQueries,Count*2048);
 SetLength(Gate,Count*2048);
 for Index:=0 to (Count*8)-1 do begin
  Move(Joined[Index*512],aQueries[Index*256],256*4);
  Move(Joined[(Index*512)+256],Gate[Index*256],256*4);
 end;

 aQueries:=PasLLMQwenNorm(aQueries,fWeights.Vector(aPrefix+'q_norm.weight',256),1e-6,true);

 // The two text towers are causal while the audio backbone sees the complete window.
 Keys:=PasLLMQwenNorm(Keys,fWeights.Vector(aPrefix+'k_norm.weight',256),1e-6,true);
 Rotate(aQueries,8);
 Rotate(Keys,2);
 if aCausal then begin
  Output:=fWeights.HostAttention(aQueries,Keys,Values,2048,512,256,0);
 end else begin
  Output:=fWeights.HostAttention(aQueries,Keys,Values,2048,512,256,0,-1,nil,nil,nil,Count);
 end;

 fWeights.Activate(pointer(Gate),length(Gate),TPasLLMActivation.Sigmoid);

 // The sigmoid gate scales the attended values before the output projection.
 for Index:=0 to length(Gate)-1 do begin
  Output[Index]:=Output[Index]*Gate[Index];
 end;
 result:=fWeights.Affine(aPrefix+'o_proj',Output,2048,aWidth,false);

end;

// The last six backbone layers read a small learned memory using only the audio queries.
procedure TPasLLMFlashDiT.Refine(const aPrefix:string;const aQueries:TPasLLMFloatDynamicArray;
                                 var aMixed:TPasLLMFloatDynamicArray;
                                 const aHeadWidth,aStart:TPasLLMInt32);
var Keys,Values,Row:TPasLLMFloatDynamicArray;
    Scale:TPasLLMFloat;
    Index,Base:TPasLLMInt32;
begin
 Keys:=fWeights.Vector(aPrefix+'refiner_key',16*2048);
 Values:=fWeights.Vector(aPrefix+'refiner_value',16*2048);
 Scale:=fWeights.Vector(aPrefix+'refiner_scale',1)[0];
 Base:=aStart*2048;
 Row:=fWeights.HostAttention(copy(aQueries,Base,length(aMixed)-Base),Keys,Values,2048,2048,
                             aHeadWidth,0,-1,nil,nil,nil,16);
 for Index:=0 to length(Row)-1 do begin
  aMixed[Base+Index]:=aMixed[Base+Index]+(Scale*Row[Index]);
 end;
end;

// The same layer sequence serves the narrower text towers and the audio backbone.
function TPasLLMFlashDiT.Tower(const aName:string;const aInput:TPasLLMFloatDynamicArray;
                               const aStart:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Width,Index,HeadWidth:TPasLLMInt32;
    Prefix,FinalName:string;
    Input,Mixed,Queries:TPasLLMFloatDynamicArray;
    Capture:PPasLLMFloatDynamicArray;
    State:TPasLLMQwenDeltaState;
    Reverse:boolean;
begin

 // The audio start offset distinguishes the two tower widths and their final norms.
 if aStart<0 then begin
  Width:=1024;
  FinalName:=aName+'norm.weight';
 end else begin
  Width:=2048;
  FinalName:=aName+'final_norm.weight';
 end;
 result:=copy(aInput);

 for Index:=0 to 23 do begin

  // The Gated DeltaNet layers alternate direction in the audio backbone only.
  Prefix:=aName+'transformer.layers.'+IntToStr(Index)+'.';
  Input:=PasLLMQwenNorm(result,fWeights.Vector(Prefix+'input_layernorm.weight',Width),1e-6,true);
  Capture:=nil;
  if (aStart>=0) and (Index>=18) then begin
   Capture:=@Queries;
  end;
  if (Index mod 4)=3 then begin
   HeadWidth:=256;
   Mixed:=Attention(Prefix+'self_attn.',Input,Width,aStart<0,Queries);
  end else begin
   HeadWidth:=128;
   Reverse:=(aStart>=0) and odd(Index);
   if Reverse then begin
    ReverseRows(Input,Width);
   end;
   State.Conv:=nil;
   State.Decay:=nil;
   State.TimeBias:=nil;
   State.Norm:=nil;
   try
    Mixed:=PasLLMQwenDeltaRows(fWeights,Prefix+'linear_attn.',Input,Width,16,16,128,128,4,
                               1e-6,State,false,Index,nil,Capture,true);
   finally
    PasLLMQwenResetDelta(fWeights,State);
   end;
   if Reverse then begin
    ReverseRows(Mixed,Width);
    if assigned(Capture) then begin
     ReverseRows(Queries,2048);
    end;
   end;
  end;

  // Both the refiner and the mixture are added before the second normalization.
  if assigned(Capture) then begin
   Refine(Prefix,Queries,Mixed,HeadWidth,aStart);
  end;
  FlashAdd(result,Mixed);
  Input:=PasLLMQwenNorm(result,fWeights.Vector(Prefix+'post_attention_layernorm.weight',Width),1e-6,true);
  FlashAdd(result,PasLLMQwenDenseMLP(fWeights,Prefix+'mlp.',Input,length(Input) div Width));

 end;
 result:=PasLLMQwenNorm(result,fWeights.Vector(FinalName,Width),1e-6,true);

end;

// Each text encoder has its own token budget and embedding table.
function TPasLLMFlashDiT.Encode(const aText:TPasLLMUTF8String;const aLyrics:boolean):TPasLLMFloatDynamicArray;
var Prefix:string;
    IDs:TPasLLMInt32DynamicArray;
begin
 if aLyrics then begin
  Prefix:='lyrics_encoder.';
  IDs:=fTokenizer.Encode(aText,true,2048);
 end else begin
  Prefix:='prompt_encoder.';
  IDs:=fTokenizer.Encode(aText,true,512);
 end;
 if assigned(fDevice) then begin
  result:=fDevice.Encode(Prefix,IDs,aLyrics,true);
 end else begin
  result:=Tower(Prefix,fWeights.Embeddings(Prefix+'embed_tokens.weight',IDs,1024),-1);
 end;
end;

// The normal render path has no intermediate text readbacks.
procedure TPasLLMFlashDiT.ConditionText(const aPrompt,aLyrics:TPasLLMUTF8String);
begin
 if assigned(fDevice) then begin
  fDevice.Encode('prompt_encoder.',fTokenizer.Encode(aPrompt,true,512),false,false);
  fDevice.Encode('lyrics_encoder.',fTokenizer.Encode(aLyrics,true,2048),true,false);
  fDevice.Condition(nil,nil);
 end else begin
  Condition(Encode(aPrompt,false),Encode(aLyrics,true));
 end;
end;

// The projected text prefix is shared by every velocity evaluation.
procedure TPasLLMFlashDiT.Condition(const aPrompt,aLyrics:TPasLLMFloatDynamicArray);
begin
 if assigned(fDevice) then begin
  fDevice.Condition(aPrompt,aLyrics);
  exit;
 end;
 fPrefix:=Concat(fWeights.Affine('model.prompt_proj',aPrompt,1024,2048),
                 fWeights.Affine('model.lyric_proj',aLyrics,1024,2048),
                 fWeights.Vector('model.vocal_ref_encoder.null_token',2048));
end;

// The source, visibility and token features depend on the window but not on solver time.
procedure TPasLLMFlashDiT.Prepare(const aCodes:TPasLLMInt32DynamicArray;const aSource:TPasLLMFloatDynamicArray);
var Source,Mask,Time:TPasLLMFloatDynamicArray;
    Times,Masks:TPasLLMInt32DynamicArray;
    Index:TPasLLMInt32;
begin

 // The time embedding repeats within each group of five audio frames.
 SetLength(Times,length(aCodes));
 SetLength(Masks,length(aCodes));
 for Index:=0 to length(aCodes)-1 do begin
  if (Index mod 5)=0 then begin
   Times[Index]:=(Index div 5)+1;
  end;
  Masks[Index]:=ord(Index<fFrames);
 end;

 // These three projections and the music token embeddings are time independent.
 Source:=fWeights.Affine('model.src_proj',aSource,128,2048);
 Mask:=fWeights.Embeddings('model.embeddings.mask_embed.weight',Masks,2048);
 Time:=fWeights.Embeddings('model.embeddings.time_embed.weight',Times,2048);
 fMusic:=fWeights.Affine('model.embeddings.ace_music_token_proj',
                         fWeights.Embeddings('model.embeddings.ace_music_token_embed.weight',aCodes,512),
                         512,2048,false);
 SetLength(fStatic,length(aCodes)*8192);
 for Index:=0 to length(aCodes)-1 do begin
  Move(Source[Index*2048],fStatic[(Index*8192)+2048],2048*4);
  Move(Mask[Index*2048],fStatic[(Index*8192)+4096],2048*4);
  Move(Time[Index*2048],fStatic[(Index*8192)+6144],2048*4);
 end;

end;

// The velocity field maps the current noisy latents to the next flow direction.
function TPasLLMFlashDiT.Velocity(const aInput:TPasLLMFloatDynamicArray;
                                  const aTime:TPasLLMFloat):TPasLLMFloatDynamicArray;
var Index,Count,Start:TPasLLMInt32;
    Value:TPasLLMFloat;
    Time,Audio,Target,Hidden:TPasLLMFloatDynamicArray;
begin

 // The time token follows both text sequences and the null vocal token.
 SetLength(Time,256);
 for Index:=0 to 127 do begin
  Value:=aTime*exp((-ln(10000.0)*Index)/128.0);
  Time[Index]:=cos(Value);
  Time[128+Index]:=sin(Value);
 end;
 Time:=fWeights.Affine('model.t_embed.mlp.0',Time,256,2048);
 for Index:=0 to 2047 do begin
  Value:=Time[Index];
  Time[Index]:=Value/(1.0+exp(-max(-80.0,Value)));
 end;
 Time:=fWeights.Affine('model.t_embed.mlp.2',Time,2048,2048);

 // The target projection fills the variable slice of each otherwise constant audio row.
 Count:=length(aInput) div 128;
 Target:=fWeights.Affine('model.target_proj',aInput,128,2048);
 for Index:=0 to Count-1 do begin
  Move(Target[Index*2048],fStatic[Index*8192],2048*4);
 end;
 Audio:=fWeights.Affine('model.proj_in',fStatic,8192,2048);
 FlashAdd(Audio,fMusic);
 Start:=(length(fPrefix) div 2048)+1;
 Hidden:=Tower('model.',Concat(fPrefix,Time,Audio),Start);

 // Pointwise depatchification followed by the flow projection.
 HTDemucsMultiply(Count,2048,2048,@Hidden[Start*2048],2048,@fOutput[0],2048,@Audio[0],2048,false,true);
 for Index:=0 to length(Audio)-1 do begin
  Audio[Index]:=Audio[Index]+fBias[Index mod 2048];
 end;
 result:=fWeights.Affine('model.flow_head',Audio,2048,128);

end;

// The solver evolves one window and preserves the immutable part of its reference.
function TPasLLMFlashDiT.Generate(const aCodes:TPasLLMInt32DynamicArray;const aReference:TPasLLMFloatDynamicArray;
                                  const aSeed:TPasLLMUInt64;const aSteps,aRedo:TPasLLMInt32;
                                  const aSolver:TPasLLMFlashSolver;
                                  const aWhole,aContinue:boolean):TPasLLMFloatDynamicArray;
var Codes:TPasLLMInt32DynamicArray;
    Noise,Source,State,First,Previous,Older,Middle,Increment:TPasLLMFloatDynamicArray;
    Index,Frame,Channel,Step,Padded,Locked:TPasLLMInt32;
    DT,Time,Factor:TPasLLMFloat;

 // The locked prefix and the optional padding frame are fixed at every evaluation.
 function Evaluate(const aState:TPasLLMFloatDynamicArray;const aT:TPasLLMFloat):TPasLLMFloatDynamicArray;
 var Input:TPasLLMFloatDynamicArray;
     Element:TPasLLMInt32;
 begin
  Input:=copy(aState);
  for Element:=0 to (Locked*128)-1 do begin
   Input[Element]:=((1.0-aT)*aReference[Element])+(aT*Noise[Element]);
  end;
  if Padded>fFrames then begin
   Move(Source[fFrames*128],Input[fFrames*128],128*4);
  end;
  result:=Velocity(Input,aT);
 end;

begin

 fFrames:=length(aCodes);

 // The overlap must leave at least one new frame in the window.
 Locked:=(length(aReference) div 128)-aRedo;
 if (fFrames<1) or (fFrames>15000) or ((not aWhole) and (fFrames>768)) or ((length(aReference) mod 128)<>0) or
    (Locked<0) or (aRedo<0) or ((length(aReference) div 128)>=fFrames) or (aSteps<1) or (aSteps>1000) or
    ((not assigned(fDevice)) and (length(fPrefix)=0)) then begin
  raise EArgumentException.Create('Invalid Flash diffusion window');
 end;
 if assigned(fDevice) then begin
  result:=fDevice.Generate(aCodes,aReference,aSeed,aSteps,aRedo,aSolver,aWhole,aContinue,fStep);
  exit;
 end;

 // Whole-song generation pads to an even length. Streaming uses a fixed random counter range.
 Padded:=fFrames+ord(aWhole and odd(fFrames));
 Codes:=copy(aCodes);
 SetLength(Codes,Padded);
 Codes[Padded-1]:=aCodes[fFrames-1];
 Source:=fWeights.Slice('silence_latents',0,min(Padded,10000)*128);
 if Padded>10000 then begin
  SetLength(Source,Padded*128);
  Move(Source[0],Source[10000*128],(Padded-10000)*128*4);
 end;
 Prepare(Codes,Source);

 // Streaming takes a prefix of a fixed noise sequence for each window.
 if aWhole then begin
  Noise:=FlashNoise(fFrames,aSeed);
 end else begin
  Noise:=FlashNoise(768,aSeed);
 end;
 State:=copy(Noise,0,fFrames*128);
 if Padded>fFrames then begin
  State:=Concat(State,copy(Source,fFrames*128,128));
 end;

 // The released flow uses a uniform grid. AB3 starts with a midpoint interval.
 Previous:=nil;
 Older:=nil;
 DT:=1.0/aSteps;
 for Step:=0 to aSteps-1 do begin
  if assigned(fStep) then begin
   fStep(Step,aSteps);
  end;

  // The solver selects a midpoint correction or a multistep estimate before the state update.
  Time:=1.0-(Step*DT);
  First:=Evaluate(State,Time);
  if (aSolver=TPasLLMFlashSolver.Midpoint) or ((aSolver=TPasLLMFlashSolver.AB3) and (Step=0)) then begin
   SetLength(Middle,length(State));
   for Index:=0 to length(State)-1 do begin
    Middle[Index]:=State[Index]-((0.5*DT)*First[Index]);
   end;
   Increment:=Evaluate(Middle,Time-(0.5*DT));
  end else if aSolver=TPasLLMFlashSolver.AB3 then begin
   SetLength(Increment,length(State));
   for Index:=0 to length(State)-1 do begin
    if Step=1 then begin
     Increment[Index]:=(1.5*First[Index])-(0.5*Previous[Index]);
    end else begin
     Increment[Index]:=(((23.0*First[Index])-(16.0*Previous[Index]))+(5.0*Older[Index]))/12.0;
    end;
   end;
  end else begin
   Increment:=First;
  end;
  for Index:=0 to length(State)-1 do begin
   State[Index]:=State[Index]-(DT*Increment[Index]);
  end;
  Older:=Previous;
  Previous:=First;
 end;

 // Keep the locked prefix exactly and blend only the editable latent tail.
 result:=copy(State,0,fFrames*128);
 if Locked>0 then begin
  Move(aReference[0],result[0],Locked*128*4);
 end;
 for Frame:=0 to aRedo-1 do begin
  Factor:=Frame/max(1,aRedo-1);
  for Channel:=0 to 127 do begin
   Index:=((Locked+Frame)*128)+Channel;
   result[Index]:=aReference[Index]+(Factor*(result[Index]-aReference[Index]));
  end;
 end;
 if assigned(fStep) then begin
  fStep(aSteps,aSteps);
 end;

end;

end.
