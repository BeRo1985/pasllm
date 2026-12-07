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
unit PasLLM.Arch.ACEStep.DiT;
{$i PasLLM.inc}

interface

uses SysUtils,Classes,PasLLM.Types,PasLLM.Tensor,PasLLM.Backend,PasLLM.Arch.ACEStep.Condition,PasLLM.Arch.ACEStep.Condition.Layers,
     PasLLM.Arch.ACEStep.Turbo.Codec,PasLLM.Arch.ACEStep.Turbo.Sampler,PasLLM.Arch.ACEStep.VAE,PasLLM.LoRA,PasLLM.Arch.Qwen3.Stack;

type TPasLLMDiTPrecision=(Auto,Q8,BF16,ReferenceFP32);

     TPasLLMACEStepTask=(Text2Music,Extract,Lego,Complete);
     // Cross-attention keys and values cached for one decoder block.
     TPasLLMDiTKV=record
      Keys:TPasLLMFloatDynamicArray;
      Values:TPasLLMFloatDynamicArray;
     end;
     TPasLLMDiTCache=array of TPasLLMDiTKV;
     TPasLLMDiTAttention=procedure(const aLayer,aHeads,aRows,aKeys:TPasLLMInt32;const aWeights:TPasLLMFloatDynamicArray) of object;
     TPasLLMDiTProgress=procedure(const aCompleted,aTotal:TPasLLMInt32) of object;

     // ACE-Step diffusion transformer and its sampling loop.
     { TPasLLMACEStepDiT }
     TPasLLMACEStepDiT=class(TPasLLMTurboCodec)
      private
       fCache:TPasLLMDiTCache;
       fWidth:TPasLLMInt32;
       fQueryWidth:TPasLLMInt32;
       fFFNWidth:TPasLLMInt32;
       fDepth:TPasLLMInt32;
       fBatch:TPasLLMInt32;
       fWeights:TStringList;
       fAdapter:TPasLLMDiTAdapter;
       fAttention:TPasLLMDiTAttention;
       fOnProgress:TPasLLMDiTProgress;
       fPrecision:TPasLLMDiTPrecision;
       fAutoPrecision:boolean;
       // The context latents the last generation conditioned every step on.
       fLastContext:TPasLLMFloatDynamicArray;
       // The step whose blocks project the encoder states into the cross-attention cache: the first one, or the one
       // where a cover switches to its plain condition.
       fCacheStep:TPasLLMInt32;
       procedure EmitShared(const aName:string;const aShape:array of TPasLLMInt64;const aValues:TPasLLMFloatDynamicArray);
       function Linear(const aOps:TPasLLMCondLayers;const aName:string;const aInput:TPasLLMCondTensor;const aOutputs:TPasLLMInt32;
                       const aPrecision:TPasLLMDiTPrecision;const aReordered:TPasLLMFloatDynamicArray=nil):TPasLLMCondTensor;
       function Project(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth,aOutputs:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function Patch(const aInput:TPasLLMFloatDynamicArray;const aFrames:TPasLLMInt32;const aOutput:boolean):TPasLLMFloatDynamicArray;
       procedure TimeEmbedding(const aName,aLabel:string;const aTime:TPasLLMFloat;out aEmbedding,aModulation:TPasLLMFloatDynamicArray);
       function Block(const aInput,aEncoder,aModulation,aRotary:TPasLLMFloatDynamicArray;const aLayer,aStep:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function Velocity(const aState,aContext,aEncoder,aRotary:TPasLLMFloatDynamicArray;const aTime:TPasLLMFloat;
                         const aStep:TPasLLMInt32):TPasLLMFloatDynamicArray;
      public
       constructor Create(const aCheckpoint:string;const aLayers:TPasLLMCondLayers;const aComparison:TPasLLMCondLayers=nil;
                          const aPrecision:TPasLLMDiTPrecision=TPasLLMDiTPrecision.Auto;
                          const aDeviceLayers:TPasLLMInt32=TPasLLMOffload.AllLayers);
       destructor Destroy; override;
       procedure LoadAdapter(const aDirectory:string;const aMultiplier:TPasLLMFloat=1;const aTrace:TPasLLMTurboTrace=nil);
       procedure UnloadAdapter;
       function Forward(const aState,aContext,aEncoder:TPasLLMFloatDynamicArray;const aMask:TPasLLMInt32DynamicArray;
                        const aTime:TPasLLMFloat;const aTrace:TPasLLMTurboTrace=nil;const aAttention:TPasLLMDiTAttention=nil):TPasLLMFloatDynamicArray;
       function LayerPrecision(const aLayer:TPasLLMInt32):TPasLLMDiTPrecision;
       function DefaultOptions:TPasLLMTurboOptions;
       class function Instruction(const aTask:TPasLLMACEStepTask;const aTracks:array of string):string; static;
       property Depth:TPasLLMInt32 read fDepth;
       property Precision:TPasLLMDiTPrecision read fPrecision;
       // The context latents of the last generation, 128 channels per frame, for a pass which replays its last step
       // with the same conditions, such as the alignment of the lyrics; empty before the first generation.
       property LastContext:TPasLLMFloatDynamicArray read fLastContext;
       property OnProgress:TPasLLMDiTProgress read fOnProgress write fOnProgress;
       // All acoustic sequences have 64 contiguous channels per frame. The caller supplies the initial Gaussian noise.
       // A cover given aPlain, the condition of the same song without cover, follows the cover condition for the
       // share CoverStrength of the steps and aPlain with the silent source for the rest.
       function Generate(const aCondition:TPasLLMCondOutput;const aSource,aSilence,aNoise:TPasLLMFloatDynamicArray;
                         const aChunkMask:TPasLLMInt32DynamicArray;const aOptions:TPasLLMTurboOptions;
                         const aClean:TPasLLMFloatDynamicArray=nil;const aRepaint:TPasLLMInt32DynamicArray=nil;
                         const aTrace:TPasLLMTurboTrace=nil;const aAudioCodes:TPasLLMInt32DynamicArray=nil;
                         const aPlain:PPasLLMCondOutput=nil):TPasLLMFloatDynamicArray;
       class function Decode(const aModel:TPasLLMACEStepVAE;const aLatents:TPasLLMFloatDynamicArray;
                             const aTrace:TPasLLMTurboTrace=nil):TPasLLMFloatDynamicArray; static;
     end;

implementation

uses Math,PasLLM.Loader.Native,PasLLM.SafeTensors;

// Check the computed tensor against its reference and report the error.
procedure CompareValues(const aName:string;const aActual,aExpected:TPasLLMFloatDynamicArray);
var Index:TPasLLMSizeInt;
    Error,Energy,Delta:TPasLLMDouble;
begin

 Error:=0;
 Energy:=0;

 for Index:=0 to length(aActual)-1 do begin
  Delta:=TPasLLMDouble(aActual[Index])-aExpected[Index];
  Error:=Error+sqr(Delta);
  Energy:=Energy+sqr(TPasLLMDouble(aExpected[Index]));
 end;

 // Compare the squared projection error with the reference energy.
 if not (Error<=(1e-10*max(1e-20,Energy))) then begin
  raise EInvalidOp.CreateFmt('CPU comparison failed at %s (relative RMS %.9g)',[aName,sqrt(Error/max(1e-20,Energy))]);
 end;

end;

// Build the sine and cosine coefficients for the rotary positions.
function RotaryTable(const aRows:TPasLLMInt32;out aCos,aSin:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Row,Pair,Index:TPasLLMInt32;
    Frequency,Angle,Sine,Cosine:TPasLLMFloat;
begin

 result:=nil;
 SetLength(result,CondCount(aRows,128));
 SetLength(aCos,length(result));
 SetLength(aSin,length(result));

 for Pair:=0 to 63 do begin

  // The rotary frequency is the reciprocal of the positive FP32 power.
  Frequency:=Power(1000000.0,TPasLLMDouble(Pair)/64);
  Frequency:=1.0/Frequency;

  for Row:=0 to aRows-1 do begin
   Angle:=Frequency*Row;
   SinCos(Angle,Sine,Cosine);
   Index:=(Row*128)+Pair;
   aCos[Index]:=Cosine;
   aCos[Index+64]:=Cosine;
   aSin[Index]:=Sine;
   aSin[Index+64]:=Sine;
   Index:=(Row*128)+(Pair*2);
   result[Index]:=Sine;
   result[Index+1]:=Cosine;
  end;

 end;

end;

{ TPasLLMACEStepDiT }

// Read the decoder dimensions and select the weight precision for inference.
constructor TPasLLMACEStepDiT.Create(const aCheckpoint:string;const aLayers,aComparison:TPasLLMCondLayers;
                                      const aPrecision:TPasLLMDiTPrecision;const aDeviceLayers:TPasLLMInt32);
var Param:TPasLLMSafeTensorsTensor;
begin

 inherited Create(aCheckpoint,aLayers,aComparison,aDeviceLayers);

 // Turbo and XL use different hidden, attention and MLP widths with the same 128-channel heads.
 Param:=EncoderFile.Find('decoder.norm_out.weight');

 if (not assigned(Param)) or (length(Param.Shape)<>1) then begin
  raise EArgumentException.Create('Missing ACE-Step decoder width');
 end;

 case Param.Shape[0] of
  2048:begin
   fWidth:=2048;
   fQueryWidth:=2048;
   fFFNWidth:=6144;
   fDepth:=24;
  end;
  2560:begin
   fWidth:=2560;
   fQueryWidth:=4096;
   fFFNWidth:=9728;
   fDepth:=32;
  end;
  else begin
   raise EArgumentException.Create('Unsupported ACE-Step decoder width');
  end;
 end;

 SetLength(fCache,fDepth);

 // Select the device weight format from the working set available to the placed model.
 fAutoPrecision:=aPrecision=TPasLLMDiTPrecision.Auto;
 fPrecision:=aPrecision;

 if fAutoPrecision then begin
  if ExecutionFor(fDepth-1,fDepth).DeviceMemoryBytes>(TPasLLMUInt64(12) shl 30) then begin
   fPrecision:=TPasLLMDiTPrecision.BF16;
  end else begin
   fPrecision:=TPasLLMDiTPrecision.Q8;
  end;
 end;

 // The placement is fixed across denoising steps, so each named projection has one packed representation.
 fWeights:=TStringList.Create;
 fWeights.Sorted:=true;
 fWeights.CaseSensitive:=true;
 fWeights.OwnsObjects:=true;

end;

// Release the adapter and discard cached packed decoder weights.
destructor TPasLLMACEStepDiT.Destroy;
begin

 FreeAndNil(fAdapter);

 if assigned(fWeights) and (fWeights.Count>0) then begin
  Execution.ReleasePacked(self);

  if assigned(Comparison) then begin
   Comparison.ReleasePacked(self);
  end;
 end;

 FreeAndNil(fWeights);
 inherited Destroy;

end;

procedure TPasLLMACEStepDiT.LoadAdapter(const aDirectory:string;const aMultiplier:TPasLLMFloat;const aTrace:TPasLLMTurboTrace);
var Replacement:TPasLLMDiTAdapter;
begin
 ModelLock.Acquire;
 try
  Replacement:=TPasLLMDiTAdapter.Create(aDirectory,EncoderFile,fDepth,aMultiplier,aTrace);
  FreeAndNil(fAdapter);
  fAdapter:=Replacement;
 finally
  ModelLock.Release;
 end;
end;

procedure TPasLLMACEStepDiT.UnloadAdapter;
begin
 ModelLock.Acquire;
 try
  FreeAndNil(fAdapter);
 finally
  ModelLock.Release;
 end;
end;

// Use Q8 for automatically placed host weights, including the shared projections outside the block stack.
function TPasLLMACEStepDiT.LayerPrecision(const aLayer:TPasLLMInt32):TPasLLMDiTPrecision;
begin
 if fAutoPrecision and (ExecutionFor(aLayer,fDepth)<>Execution) then begin
  result:=TPasLLMDiTPrecision.Q8;
 end else begin
  result:=fPrecision;
 end;
end;

// Send a diffusion tensor to the active trace callback.
procedure TPasLLMACEStepDiT.EmitShared(const aName:string;const aShape:array of TPasLLMInt64;const aValues:TPasLLMFloatDynamicArray);
var Shape:TPasLLMSafeTensorsShape;
    Index:TPasLLMInt32;
begin

 if not assigned(fTrace) then begin
  exit;
 end;

 if fBatch=1 then begin
  Emit(aName,aShape,aValues);
  exit;
 end;

 // Both branches see the same timestep and initial patch sequence.
 SetLength(Shape,length(aShape));

 for Index:=0 to length(Shape)-1 do begin
  Shape[Index]:=aShape[Index];
 end;

 Shape[0]:=2;

 Emit(aName,Shape,Concat(aValues,aValues));

end;

// Build the conditioning instruction for the selected music task.
class function TPasLLMACEStepDiT.Instruction(const aTask:TPasLLMACEStepTask;const aTracks:array of string):string;
var Index:TPasLLMInt32;
    Tracks:string;
begin

 if (aTask in [TPasLLMACEStepTask.Extract,TPasLLMACEStepTask.Lego]) and (length(aTracks)>1) then begin
  raise EArgumentException.Create('Extract and Lego take one track name');
 end;

 // Keep the supplied ordering for a completion involving multiple instruments.
 Tracks:='';

 for Index:=0 to length(aTracks)-1 do begin

  if Trim(aTracks[Index])='' then begin
   raise EArgumentException.Create('Empty ACE-Step track name');
  end;

  if Index>0 then begin
   Tracks:=Tracks+' | ';
  end;

  Tracks:=Tracks+UpperCase(Trim(aTracks[Index]));

 end;

 case aTask of
  TPasLLMACEStepTask.Text2Music:begin
   result:='Fill the audio semantic mask based on the given conditions:';
  end;
  TPasLLMACEStepTask.Extract:begin
   result:=('Extract the '+Trim(Tracks+' track'))+' from the audio:';
  end;
  TPasLLMACEStepTask.Lego:begin
   result:=('Generate the '+Trim(Tracks+' track'))+' based on the audio context:';
  end;
  TPasLLMACEStepTask.Complete:begin
   result:='Complete the input track';

   if Tracks<>'' then begin
    result:=(result+' with ')+Tracks;
   end;

   result:=result+':';
  end;
 end;

end;

function TPasLLMACEStepDiT.DefaultOptions:TPasLLMTurboOptions;
begin
 if fDepth=32 then begin
  result:=TPasLLMTurboOptions.XLDefaults;
 end else begin
  result:=TPasLLMTurboOptions.Defaults;
 end;
end;

// Project the input rows through the named weight matrix.
function TPasLLMACEStepDiT.Linear(const aOps:TPasLLMCondLayers;const aName:string;const aInput:TPasLLMCondTensor;const aOutputs:TPasLLMInt32;
                                    const aPrecision:TPasLLMDiTPrecision;const aReordered:TPasLLMFloatDynamicArray):TPasLLMCondTensor;
var Data:TPasLLMFloatDynamicArray;
    Weight:TPasLLMTensor;
    Kind:TPasLLMTensorDataType;
    Index,Count:TPasLLMInt32;
    Owner:TObject;
begin

 // Reference execution consumes the original floating-point values at every projection.
 Data:=aReordered;

 if aPrecision=TPasLLMDiTPrecision.ReferenceFP32 then begin

  if length(Data)=0 then begin
   Data:=Weights(aName+'.weight',[aOutputs,aInput.Width]);
  end;

  result:=aOps.Project(aInput,aOps.Load(Data,aInput.Width));
  exit;

 end;

 // Keep packed weights between steps where the host can address the complete model.
 Weight:=nil;
 {$if SizeOf(Pointer)>=8}
 Owner:=self;
 {$else}
 Owner:=nil;
 {$ifend}
 try

  if fWeights.Find(aName,Index) then begin
   Weight:=TPasLLMTensor(fWeights.Objects[Index]);
  end else begin

   if length(Data)=0 then begin
    Data:=Weights(aName+'.weight',[aOutputs,aInput.Width]);
   end;

   Count:=CondCount(aOutputs,aInput.Width);

   if (length(Data)<>Count) or ((aInput.Width mod 32)<>0) then begin
    raise EArgumentException.Create('Invalid packed projection '+aName);
   end;

   Kind:=TPasLLMTensorDataType.BF16;

   if aPrecision=TPasLLMDiTPrecision.Q8 then begin
    Kind:=TPasLLMTensorDataType.Q80;
   end;

   Weight:=TPasLLMTensor.Create(Count,Kind);

   try

    if Kind=TPasLLMTensorDataType.Q80 then begin
     QuantizeQ80LikeConvertPy(Pointer(Data),Weight.Values,Count);
    end else begin
     Weight.Quantize(Pointer(Data),Count);
    end;

    if assigned(Owner) then begin
     fWeights.AddObject(aName,Weight);
    end;

   except
    FreeAndNil(Weight);
    raise;
   end;

  end;

  result:=aOps.ProjectPacked(aInput,Weight,Owner);

 finally
  if not assigned(Owner) then begin
   FreeAndNil(Weight);
  end;
 end;

end;

function TPasLLMACEStepDiT.Project(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth,aOutputs:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Bias,Reference:TPasLLMFloatDynamicArray;
    Selected:TPasLLMCondLayers;

 function Run(const aOps:TPasLLMCondLayers):TPasLLMFloatDynamicArray;
 var Value:TPasLLMCondTensor;
 begin
  aOps.BeginLayer;
  try
   Value:=Linear(aOps,aName,aOps.Load(aInput,aWidth),aOutputs,LayerPrecision(-1));
   result:=aOps.Read(aOps.Combine(Value,aOps.Load(Bias,aOutputs),false));
  finally
   aOps.EndLayer;
  end;
 end;

begin
 Bias:=Weights(aName+'.bias',[aOutputs]);
 Selected:=ExecutionFor(-1,fDepth);
 result:=Run(Selected);
 if assigned(Comparison) and (Selected<>Comparison) then begin
  Reference:=Run(Comparison);
  CompareValues(aName,result,Reference);
 end;
end;

// Group adjacent latent frames into the input patches of the decoder.
function TPasLLMACEStepDiT.Patch(const aInput:TPasLLMFloatDynamicArray;const aFrames:TPasLLMInt32;const aOutput:boolean):TPasLLMFloatDynamicArray;
var Weight,Bias,Input,Raw,Converted:TPasLLMFloatDynamicArray;
    Selected:TPasLLMCondLayers;
    Tokens,Row,Column,Phase,Width,Projected:TPasLLMInt32;
    Name:string;

 function Run(const aOps:TPasLLMCondLayers):TPasLLMFloatDynamicArray;
 var Value:TPasLLMCondTensor;
 begin
  aOps.BeginLayer;
  try
   Value:=Linear(aOps,Name,aOps.Load(Input,Width),Projected,LayerPrecision(-1),Weight);
   Value:=aOps.Combine(Value,aOps.Load(Bias,Projected),false);
   result:=aOps.Read(Value);
  finally
   aOps.EndLayer;
  end;
 end;

begin

 Tokens:=(aFrames+1) div 2;

 if aOutput then begin

  // Transposed convolution maps each token to two consecutive 64-channel frames.
  Name:='decoder.proj_out.1';
  Width:=fWidth;
  Projected:=128;
  Raw:=Weights(Name+'.weight',[fWidth,64,2]);
  SetLength(Weight,length(Raw));

  for Row:=0 to fWidth-1 do begin
   for Column:=0 to 63 do begin
    for Phase:=0 to 1 do begin
     Weight[(((Phase*64)+Column)*fWidth)+Row]:=Raw[(((Row*64)+Column)*2)+Phase];
    end;
   end;
  end;

  Raw:=Weights(Name+'.bias',[64]);
  SetLength(Bias,128);
  Move(Raw[0],Bias[0],64*SizeOf(TPasLLMFloat));
  Move(Raw[0],Bias[64],64*SizeOf(TPasLLMFloat));
  Input:=aInput;

 end else begin

  // Flatten the learned convolution in frame-major order and zero-pad an odd final patch.
  Name:='decoder.proj_in.1';
  Width:=384;
  Projected:=fWidth;
  Raw:=Weights(Name+'.weight',[fWidth,192,2]);
  SetLength(Weight,length(Raw));

  for Row:=0 to fWidth-1 do begin
   for Column:=0 to 191 do begin
    for Phase:=0 to 1 do begin
     Weight[((Row*384)+(Phase*192))+Column]:=Raw[(((Row*192)+Column)*2)+Phase];
    end;
   end;
  end;

  Bias:=Weights(Name+'.bias',[fWidth]);
  Input:=aInput;

  if odd(aFrames) then begin
   SetLength(Input,CondCount(Tokens,384));
  end;

 end;

 // The patch projections share the placement of the input and output stages.
 Selected:=ExecutionFor(-1,fDepth);
 result:=Run(Selected);

 if assigned(Comparison) and (Selected<>Comparison) then begin
  Converted:=Run(Comparison);
  CompareValues(Name,result,Converted);
 end;

 // Trim the padded second frame of an odd final output patch.
 if aOutput then begin
  SetLength(result,CondCount(aFrames,64));
 end;

end;

// Project sinusoidal diffusion time features into the embedding and modulation vectors.
procedure TPasLLMACEStepDiT.TimeEmbedding(const aName,aLabel:string;const aTime:TPasLLMFloat;
                                           out aEmbedding,aModulation:TPasLLMFloatDynamicArray);
// Natural logarithm of the timestep embedding's frequency period.
const LogPeriod:TPasLLMFloat=9.210340371976184;
var Values:TPasLLMFloatDynamicArray;
    Index:TPasLLMInt32;
    Phase,PowerValue,ScaledTime:TPasLLMFloat;

 procedure Activate(var aValues:TPasLLMFloatDynamicArray);
 var Element:TPasLLMInt32;
 begin
  for Element:=0 to length(aValues)-1 do begin
   aValues[Element]:=aValues[Element]/(1.0+exp(-TPasLLMDouble(aValues[Element])));
  end;
 end;

begin

 SetLength(Values,256);

 // Round the scaled timestep before multiplying by the individual frequencies.
 ScaledTime:=aTime*1000.0;

 for Index:=0 to 127 do begin
  PowerValue:=((-LogPeriod)*Index)/128.0;
  Phase:=exp(PowerValue);
  Phase:=ScaledTime*Phase;
  SinCos(Phase,Values[Index+128],Values[Index]);
 end;

 // Project the sinusoidal features into the model's time embedding.
 Values:=Project(aName+'.linear_1',Values,256,fWidth);
 Activate(Values);
 aEmbedding:=Project(aName+'.linear_2',Values,fWidth,fWidth);
 EmitShared(aLabel+'.temb',[1,fWidth],aEmbedding);
 Values:=copy(aEmbedding);
 Activate(Values);
 aModulation:=Project(aName+'.time_proj',Values,fWidth,6*fWidth);
 EmitShared(aLabel+'.timestep_proj',[1,6,fWidth],aModulation);

end;

// Apply attention, feed-forward and residual updates for one decoder block.
function TPasLLMACEStepDiT.Block(const aInput,aEncoder,aModulation,aRotary:TPasLLMFloatDynamicArray;
                                   const aLayer,aStep:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Name,LabelName:string;
    Rows,EncoderRows:TPasLLMInt32;
    Params,Reference:TPasLLMFloatDynamicArray;
    NewCache,ReferenceCache:TPasLLMDiTKV;
    Selected:TPasLLMCondLayers;
    PackedPrecision:TPasLLMDiTPrecision;

 // Apply one diffusion block using the supplied execution backend.
 function Run(const aOps:TPasLLMCondLayers;const aReport:boolean;var aCache:TPasLLMDiTKV):TPasLLMFloatDynamicArray;
 var Input,Value,Skip,Memory,Table,Q,K,V,Gate,Up:TPasLLMCondTensor;
     Parts:array[0..5] of TPasLLMCondTensor;
     Index,Radius:TPasLLMInt32;
     Detail:boolean;
     Probabilities:TPasLLMFloatDynamicArray;

  // Look up the named weight tensor in the checkpoint.
  function Weight(const aSuffix:string;const aRows,aWidth:TPasLLMInt32):TPasLLMCondTensor;
  begin
   if aRows=0 then begin
    result:=aOps.Load(Weights((Name+aSuffix)+'.weight',[aWidth]),aWidth);
   end else begin
    result:=aOps.Load(Weights((Name+aSuffix)+'.weight',[aRows,aWidth]),aWidth);
   end;
  end;

  function Linear(const aValues:TPasLLMCondTensor;const aSuffix:string;const aWidth:TPasLLMInt32):TPasLLMCondTensor;
  begin
   result:=self.Linear(aOps,Name+aSuffix,aValues,aWidth,PackedPrecision);
   if assigned(fAdapter) then begin
    result:=fAdapter.Apply(aOps,Name+aSuffix,aValues,result);
   end;
  end;

  procedure Tap(const aSuffix:string;const aValue:TPasLLMCondTensor;const aHeads:boolean=false);
  begin
   if Detail then begin
    if aHeads then begin
     Emit(LabelName+aSuffix,[fBatch,aValue.Rows div fBatch,aValue.Width div 128,128],aOps.Read(aValue));
    end else begin
     Emit(LabelName+aSuffix,[fBatch,aValue.Rows div fBatch,aValue.Width],aOps.Read(aValue));
    end;
   end;
  end;

  // Reorder cached attention values into the trace tensor layout.
  procedure CacheTrace(const aSuffix:string;const aValues:TPasLLMFloatDynamicArray);
  var Branch,Head,Row,Offset:TPasLLMInt32;
      Ordered:TPasLLMFloatDynamicArray;
  begin

   if aReport and assigned(fTrace) then begin

    SetLength(Ordered,length(aValues));

    for Branch:=0 to fBatch-1 do begin

     Offset:=(Branch*EncoderRows)*1024;

     for Head:=0 to 7 do begin
      for Row:=0 to EncoderRows-1 do begin
       Move(aValues[Offset+(((Row*8)+Head)*128)],Ordered[Offset+(((Head*EncoderRows)+Row)*128)],128*SizeOf(TPasLLMFloat));
      end;
     end;

    end;

    Emit((Name+'.cross_attn.')+aSuffix,[fBatch,8,EncoderRows,128],Ordered);

   end;

  end;

 begin

  Detail:=((aReport and assigned(fTrace)) and (aStep=0)) and (aLayer<2);
  aOps.BeginLayer;

  try

   Input:=aOps.Load(aInput,fWidth);
   Table:=aOps.Load(aRotary,128);

   for Index:=0 to 5 do begin
    Parts[Index]:=aOps.Load(copy(Params,Index*fWidth,fWidth),fWidth);
   end;

   // Adaptive self-attention uses RoPE and alternating local and full visibility.
   Value:=aOps.Norm(Input,Weight('.self_attn_norm',0,fWidth));

   Tap('.self_attn_norm',Value);
   Value:=aOps.ScaleAdd(Value,Parts[1],Parts[0],true);

   Tap('.self_attn.input',Value);
   Q:=Linear(Value,'.self_attn.q_proj',fQueryWidth);

   Tap('.self_attn.q_proj',Q);
   Q:=aOps.Norm(Q,Weight('.self_attn.q_norm',0,128));

   Tap('.self_attn.q_norm',Q,true);
   K:=Linear(Value,'.self_attn.k_proj',1024);

   Tap('.self_attn.k_proj',K);
   K:=aOps.Norm(K,Weight('.self_attn.k_norm',0,128));

   Tap('.self_attn.k_norm',K,true);
   V:=Linear(Value,'.self_attn.v_proj',1024);

   Tap('.self_attn.v_proj',V);
   Radius:=0;

   if not odd(aLayer) then begin
    Radius:=128;
   end;

   Value:=aOps.Attend(aOps.Rotate(Q,Table),aOps.Rotate(K,Table),V,nil,false,Radius,0,fBatch);

   Tap('.self_attn.o_proj.input',Value);
   Value:=Linear(Value,'.self_attn.o_proj',fWidth);

   Tap('.self_attn.o_proj',Value);
   Tap('.self_attn',Value);
   Skip:=aOps.ScaleAdd(Value,Parts[2],Input,false);

   // Only the first denoising step projects the fixed conditioning keys and values.
   Value:=aOps.Norm(Skip,Weight('.cross_attn_norm',0,fWidth));

   Tap('.cross_attn_norm',Value);
   Q:=Linear(Value,'.cross_attn.q_proj',fQueryWidth);

   Tap('.cross_attn.q_proj',Q);
   Q:=aOps.Norm(Q,Weight('.cross_attn.q_norm',0,128));

   Tap('.cross_attn.q_norm',Q,true);

   if aStep=fCacheStep then begin

    Memory:=aOps.Load(aEncoder,fWidth);
    K:=Linear(Memory,'.cross_attn.k_proj',1024);

    Tap('.cross_attn.k_proj',K);
    K:=aOps.Norm(K,Weight('.cross_attn.k_norm',0,128));

    Tap('.cross_attn.k_norm',K,true);
    V:=Linear(Memory,'.cross_attn.v_proj',1024);

    Tap('.cross_attn.v_proj',V);
    aCache.Keys:=aOps.Read(K);
    aCache.Values:=aOps.Read(V);
    CacheTrace('k_cache',aCache.Keys);
    CacheTrace('v_cache',aCache.Values);

   end else begin
    K:=aOps.Load(fCache[aLayer].Keys,1024);
    V:=aOps.Load(fCache[aLayer].Values,1024);
   end;

   if aReport and assigned(fAttention) then begin
    Value:=aOps.Attend(Q,K,V,nil,false,0,0,fBatch,false,@Probabilities);
    fAttention(aLayer,fQueryWidth div 128,Rows,EncoderRows,Probabilities);
   end else begin
    Value:=aOps.Attend(Q,K,V,nil,false,0,0,fBatch);
   end;

   Tap('.cross_attn.o_proj.input',Value);
   Value:=Linear(Value,'.cross_attn.o_proj',fWidth);

   Tap('.cross_attn.o_proj',Value);
   Tap('.cross_attn',Value);
   Skip:=aOps.Combine(Skip,Value,false);

   // Apply the second adaptive normalization and gated residual around the SwiGLU network.
   Value:=aOps.Norm(Skip,Weight('.mlp_norm',0,fWidth));

   Tap('.mlp_norm',Value);
   Value:=aOps.ScaleAdd(Value,Parts[4],Parts[3],true);

   Tap('.mlp.input',Value);
   Gate:=Linear(Value,'.mlp.gate_proj',fFFNWidth);
   Up:=Linear(Value,'.mlp.up_proj',fFFNWidth);
   Value:=aOps.Combine(Gate,Up,true);

   Tap('.mlp.down_proj.input',Value);
   Value:=Linear(Value,'.mlp.down_proj',fWidth);

   Tap('.mlp',Value);
   result:=aOps.Read(aOps.ScaleAdd(Value,Parts[5],Skip,false));

  finally
   aOps.EndLayer;
  end;

 end;

var Index:TPasLLMInt32;
begin

 Rows:=length(aInput) div (fWidth*fBatch);
 EncoderRows:=length(aEncoder) div (fWidth*fBatch);
 Name:='decoder.layers.'+IntToStr(aLayer);
 LabelName:=(('step.'+IntToStr(aStep))+'.')+Name;

 if (aStep=0) and (aLayer=0) then begin
  EmitShared(LabelName+'.timestep_proj',[1,6,fWidth],aModulation);
 end;

 // Load the learned modulation offsets for this block.
 Params:=Weights(Name+'.scale_shift_table',[1,6,fWidth]);

 for Index:=0 to length(Params)-1 do begin
  Params[Index]:=Params[Index]+aModulation[Index];
 end;

 // Evaluate the block with its persistent cross-attention cache.
 Selected:=ExecutionFor(aLayer,fDepth);
 PackedPrecision:=LayerPrecision(aLayer);
 result:=Run(Selected,true,NewCache);

 if assigned(Comparison) and (Selected<>Comparison) then begin

  Reference:=Run(Comparison,false,ReferenceCache);
  CompareValues(LabelName,result,Reference);

  if aStep=fCacheStep then begin
   CompareValues(Name+'.k_cache',NewCache.Keys,ReferenceCache.Keys);
   CompareValues(Name+'.v_cache',NewCache.Values,ReferenceCache.Values);
  end;

 end;

 // Preserve the cross-attention keys and values from this block's actual execution backend.
 if aStep=fCacheStep then begin
  fCache[aLayer]:=NewCache;
 end;

 if (fBatch=1) or (aStep=0) then begin
  Emit(LabelName,[fBatch,Rows,fWidth],result);
 end;

end;

// Evaluate the denoising velocity for the supplied latent state and timestep.
function TPasLLMACEStepDiT.Velocity(const aState,aContext,aEncoder,aRotary:TPasLLMFloatDynamicArray;const aTime:TPasLLMFloat;
                                     const aStep:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Prefix:string;
    T,R,ModT,ModR,Values,Params:TPasLLMFloatDynamicArray;
    Frames,Tokens,Row,Layer,Index,Channel:TPasLLMInt32;
begin

 Frames:=length(aState) div 64;
 Tokens:=(Frames+1) div 2;
 Prefix:=('step.'+IntToStr(aStep))+'.decoder.';
 TimeEmbedding('decoder.time_embed',Prefix+'time_embed',aTime,T,ModT);
 TimeEmbedding('decoder.time_embed_r',Prefix+'time_embed_r',0.0,R,ModR);

 for Index:=0 to length(ModT)-1 do begin
  ModT[Index]:=ModT[Index]+ModR[Index];
 end;

 // The convolution sees the per-frame context first and the evolving 64-channel latent last.
 SetLength(Values,CondCount(Frames,192));

 for Row:=0 to Frames-1 do begin
  Move(aContext[Row*128],Values[Row*192],128*SizeOf(TPasLLMFloat));
  Move(aState[Row*64],Values[(Row*192)+128],64*SizeOf(TPasLLMFloat));
 end;

 EmitShared(Prefix+'proj_in.input',[1,Frames,192],Values);
 Values:=Patch(Values,Frames,false);
 EmitShared(Prefix+'proj_in',[1,Tokens,fWidth],Values);

 if fBatch=2 then begin
  Values:=Concat(Values,Values);
 end;

 for Layer:=0 to fDepth-1 do begin
  Values:=Block(Values,aEncoder,ModT,aRotary,Layer,aStep);
 end;

 // Both rows of the final scale-shift table receive the summed time embedding.
 Values:=Stage(ExecutionFor(-1,fDepth),EncoderFile,'decoder.norm_out',TPasLLMCondStage.Norm,Values,nil,fWidth,fWidth,nil,false,0);

 Emit(Prefix+'norm_out',[fBatch,Tokens,fWidth],Values);
 Params:=Weights('decoder.scale_shift_table',[1,2,fWidth]);

 for Channel:=0 to fWidth-1 do begin
  T[Channel]:=T[Channel]+R[Channel];
  Params[Channel]:=Params[Channel]+T[Channel];
  Params[fWidth+Channel]:=1.0+(Params[fWidth+Channel]+T[Channel]);
 end;

 // Apply the final scale and shift to each hidden channel.
 for Index:=0 to length(Values)-1 do begin
  Channel:=Index mod fWidth;
  Values[Index]:=(Values[Index]*Params[fWidth+Channel])+Params[Channel];
 end;

 Emit(Prefix+'proj_out.input',[fBatch,Tokens,fWidth],Values);

 // An odd patch is padded separately for each song in the batch.
 result:=Patch(Values,(Tokens*2)*fBatch,true);

 if odd(Frames) then begin
  if fBatch=2 then begin
   Move(result[(Frames+1)*64],result[Frames*64],CondCount(Frames,64)*SizeOf(TPasLLMFloat));
  end;

  SetLength(result,CondCount(Frames,64*fBatch));
 end;

end;

// Evaluate a single conditional velocity using the same projection and block path as generation.
function TPasLLMACEStepDiT.Forward(const aState,aContext,aEncoder:TPasLLMFloatDynamicArray;const aMask:TPasLLMInt32DynamicArray;
                                    const aTime:TPasLLMFloat;const aTrace:TPasLLMTurboTrace;const aAttention:TPasLLMDiTAttention):TPasLLMFloatDynamicArray;
var Encoder,Rotary,Cosines,Sines:TPasLLMFloatDynamicArray;
    Frames,Index:TPasLLMInt32;
begin

 Frames:=length(aState) div 64;

 if ((((Frames<1) or ((length(aState) mod 64)<>0)) or (length(aContext)<>CondCount(Frames,128))) or
    (length(aMask)<1)) or (length(aEncoder)<>CondCount(length(aMask),2048)) then begin
  raise EArgumentException.Create('Invalid ACE-Step decoder inputs');
 end;

 ModelLock.Acquire;

 try
  fTrace:=aTrace;
  fAttention:=aAttention;
  fBatch:=1;
  Encoder:=Project('decoder.condition_embedder',aEncoder,2048,fWidth);
  Rotary:=RotaryTable((Frames+1) div 2,Cosines,Sines);
  result:=Velocity(aState,aContext,Encoder,Rotary,aTime,0);
 finally
  for Index:=0 to length(fCache)-1 do begin
   fCache[Index].Keys:=nil;
   fCache[Index].Values:=nil;
  end;

  fTrace:=nil;
  fAttention:=nil;
  ModelLock.Release;
 end;

end;

// Integrate the model predictions to produce the requested audio latents.
function TPasLLMACEStepDiT.Generate(const aCondition:TPasLLMCondOutput;const aSource,aSilence,aNoise:TPasLLMFloatDynamicArray;
                                      const aChunkMask:TPasLLMInt32DynamicArray;const aOptions:TPasLLMTurboOptions;
                                      const aClean:TPasLLMFloatDynamicArray;const aRepaint:TPasLLMInt32DynamicArray;
                                      const aTrace:TPasLLMTurboTrace;const aAudioCodes:TPasLLMInt32DynamicArray;
                                      const aPlain:PPasLLMCondOutput):TPasLLMFloatDynamicArray;
var Schedule,Context,Acoustic,Encoder,Rotary,Cosines,Sines,VelocityValues,Mask:TPasLLMFloatDynamicArray;
    Unconditional,Conditional,Momentum:TPasLLMFloatDynamicArray;
    Frames,Tokens,Step,Index,Cutoff,CoverSteps,Start:TPasLLMInt32;
    Next,Nearest:TPasLLMFloat;
    Prefix:string;

 // The encoder states of a condition projected for the cross-attention, with the null condition beside them where
 // the guidance runs a second branch.
 function ProjectEncoder(const aStates:TPasLLMFloatDynamicArray;const aRows:TPasLLMInt32):TPasLLMFloatDynamicArray;
 var Row:TPasLLMInt32;
     NullToken,Empty:TPasLLMFloatDynamicArray;
 begin

  result:=aStates;

  if fBatch=2 then begin

   NullToken:=Weights('null_condition_emb',[1,1,2048]);
   SetLength(Empty,length(aStates));

   for Row:=0 to aRows-1 do begin
    Move(NullToken[0],Empty[Row*2048],2048*SizeOf(TPasLLMFloat));
   end;

   result:=Concat(result,Empty);

  end;

  result:=Project('decoder.condition_embedder',result,2048,fWidth);

 end;

begin

 Frames:=length(aNoise) div 64;

 if ((((((Frames<1) or ((length(aNoise) mod 64)<>0)) or (length(aSource)<>length(aNoise))) or
    (length(aCondition.HiddenStates)<>CondCount(length(aCondition.AttentionMask),2048))) or
    ((length(aRepaint)>0) and ((length(aClean)<>length(aNoise)) or (length(aRepaint)<>Frames)))) or
    (not ((aOptions.RepaintInjection>=0) and (aOptions.RepaintInjection<=1)))) or (aOptions.RepaintFadeFrames<0) then begin
  raise EArgumentException.Create('Invalid turbo generation inputs');
 end;

 // The plain condition of a cover, its share of the steps and the start from the renoised source.
 if (assigned(aPlain) and ((length(aPlain^.HiddenStates)<>CondCount(length(aPlain^.AttentionMask),2048)) or
                           (length(aSilence)<length(aNoise)))) or
    (not ((aOptions.CoverStrength>=0) and (aOptions.CoverStrength<=1))) or
    (not ((aOptions.CoverNoise>=0) and (aOptions.CoverNoise<=1))) then begin
  raise EArgumentException.Create('Invalid cover generation inputs');
 end;

 // Build the shifted timestep schedule for this diffusion run.
 if fDepth=32 then begin
  Schedule:=DiffusionSchedule(aOptions.Shift,aOptions.Steps);
 end else begin
  Schedule:=TurboSchedule(aOptions.Shift,aOptions.Steps);
 end;

 Tokens:=(Frames+1) div 2;
 ModelLock.Acquire;

 try

  fTrace:=aTrace;
  fBatch:=1;

  if aOptions.GuidanceScale>1 then begin
   fBatch:=2;
  end;

  // Replace the cover source with acoustic hints from supplied codes or the FSQ encoder.
  Acoustic:=aSource;

  if aOptions.Cover or assigned(aTrace) then begin

   if length(aAudioCodes)>0 then begin
    Context:=CodeHints(aAudioCodes,Frames);
   end else begin
    Context:=Hints(aSource,aSilence);
   end;

   if aOptions.Cover then begin
    Acoustic:=Context;
   end;

  end;

  // Pack the conditioning and prepare the rotary tables shared by every step.
  Context:=ContextLatents(Acoustic,aChunkMask);
  fLastContext:=Context;
  SetLength(Mask,length(aCondition.AttentionMask));

  for Index:=0 to length(Mask)-1 do begin
   Mask[Index]:=aCondition.AttentionMask[Index];
  end;

  Emit('cond.encoder_hidden_states',[1,length(Mask),2048],aCondition.HiddenStates);
  Emit('cond.encoder_attention_mask',[1,length(Mask)],Mask);
  Emit('cond.context_latents',[1,Frames,128],Context);
  Encoder:=ProjectEncoder(aCondition.HiddenStates,length(Mask));

  Emit('step.0.decoder.condition_embedder',[fBatch,length(Mask),fWidth],Encoder);
  Rotary:=RotaryTable(Tokens,Cosines,Sines);

  Emit('step.0.decoder.rotary_emb.cos',[1,Tokens,128],Cosines);
  Emit('step.0.decoder.rotary_emb.sin',[1,Tokens,128],Sines);

  if fBatch=2 then begin
   Rotary:=Concat(Rotary,Rotary);
  end;

  // Diffuse from the supplied noise and reinsert the noised clean source after the selected steps.
  result:=aNoise;

  Emit('noise',[1,Frames,64],result);

  // A cover that starts from its source: the source renoised at the time of the schedule nearest to one minus the
  // strength, the schedule from there on.
  if aOptions.CoverNoise>0 then begin

   Start:=0;
   for Index:=1 to length(Schedule)-1 do begin
    if abs(Schedule[Index]-(1.0-aOptions.CoverNoise))<abs(Schedule[Start]-(1.0-aOptions.CoverNoise)) then begin
     Start:=Index;
    end;
   end;

   Nearest:=Schedule[Start];
   result:=nil;
   SetLength(result,length(aNoise));
   for Index:=0 to length(result)-1 do begin
    result[Index]:=(Nearest*aNoise[Index])+((1.0-Nearest)*aSource[Index]);
   end;

   Schedule:=copy(Schedule,Start,length(Schedule)-Start);

  end;

  Emit('schedule',[length(Schedule)],Schedule);
  Cutoff:=round(aOptions.RepaintInjection*length(Schedule));

  // The steps that follow the cover condition before the plain one takes over.
  CoverSteps:=length(Schedule);
  if assigned(aPlain) then begin
   CoverSteps:=trunc(length(Schedule)*aOptions.CoverStrength);
  end;

  for Step:=0 to length(Schedule)-1 do begin

   // The plain condition from the step where the cover lets go: its encoder states, the silent source in the
   // context and a cross-attention cache of its own.
   if assigned(aPlain) and (Step=CoverSteps) then begin
    Encoder:=ProjectEncoder(aPlain^.HiddenStates,length(aPlain^.AttentionMask));
    Context:=ContextLatents(copy(aSilence,0,Frames*64),aChunkMask);
    fCacheStep:=Step;
   end;

   Prefix:=('step.'+IntToStr(Step))+'.';

   Emit(Prefix+'xt',[1,Frames,64],result);
   Emit(Prefix+'t',[1],copy(Schedule,Step,1));
   VelocityValues:=Velocity(result,Context,Encoder,Rotary,Schedule[Step],Step);

   if fBatch=2 then begin

    Conditional:=copy(VelocityValues,0,length(result));
    Unconditional:=copy(VelocityValues,length(result),length(result));

    Emit(Prefix+'vt_cond',[1,Frames,64],Conditional);
    Emit(Prefix+'vt_uncond',[1,Frames,64],Unconditional);
    VelocityValues:=ProjectedGuidance(Conditional,Unconditional,Momentum,aOptions.GuidanceScale,Prefix+'apg.',fTrace);

   end else begin
    Emit(Prefix+'vt',[1,Frames,64],VelocityValues);
   end;

   Next:=0;

   if (Step+1)<length(Schedule) then begin
    Next:=Schedule[Step+1];
   end;

   result:=TurboEuler(result,VelocityValues,Schedule[Step],Next,aOptions.DCW,Prefix+'dcw.',fTrace);

   Emit(Prefix+'x',[1,Frames,64],result);

   if ((length(aRepaint)>0) and (Step<Cutoff)) and (Step<(length(Schedule)-1)) then begin
    TurboInject(result,aClean,aNoise,aRepaint,Next);

    Emit(Prefix+'repaint.injected',[1,Frames,64],result);
   end;

   // Report each completed update, including any repaint injection, to the caller.
   if assigned(fOnProgress) then begin
    fOnProgress(Step+1,length(Schedule));
   end;

  end;

  // Blend the final latent into the clean source at both repaint boundaries.
  if (length(aRepaint)>0) and (aOptions.RepaintFadeFrames>0) then begin
   Emit('repaint.pre_blend',[1,Frames,64],result);
   result:=TurboBlend(result,aClean,aRepaint,aOptions.RepaintFadeFrames);
  end;

  Emit('target_latents',[1,Frames,64],result);

 finally
  for Index:=0 to length(fCache)-1 do begin
   fCache[Index]:=Default(TPasLLMDiTKV);
  end;

  fCacheStep:=0;
  fTrace:=nil;
  ModelLock.Release;
 end;

end;

// Decode the model output into the requested audio representation.
class function TPasLLMACEStepDiT.Decode(const aModel:TPasLLMACEStepVAE;const aLatents:TPasLLMFloatDynamicArray;
                                          const aTrace:TPasLLMTurboTrace):TPasLLMFloatDynamicArray;
var Planar:TPasLLMFloatDynamicArray;
    Frames,Frame,Channel:TPasLLMInt32;
    Index:TPasLLMSizeInt;
    Peak:TPasLLMFloat;
begin

 Frames:=length(aLatents) div 64;

 if ((not assigned(aModel)) or (Frames=0)) or ((length(aLatents) mod 64)<>0) then begin
  raise EArgumentException.Create('Invalid turbo VAE decode inputs');
 end;

 SetLength(Planar,length(aLatents));

 for Frame:=0 to Frames-1 do begin
  for Channel:=0 to 63 do begin
   Planar[(Channel*Frames)+Frame]:=aLatents[(Frame*64)+Channel];
  end;
 end;

 if assigned(aTrace) then begin
  aTrace('vae_decode.latents',[1,64,Frames],Planar);
 end;

 // Decode the planar latents back to stereo audio.
 result:=aModel.Decode(Planar);

 if assigned(aTrace) then begin
  aTrace('vae_decode.audio',[1,2,length(result) div 2],result);
 end;

 // Measure the decoded waveform peak before applying output gain.
 Peak:=1.0;

 for Index:=0 to length(result)-1 do begin
  Peak:=max(Peak,abs(result[Index]));
 end;

 if Peak>1.0 then begin
  for Index:=0 to length(result)-1 do begin
   result[Index]:=result[Index]/Peak;
  end;
 end;

 if assigned(aTrace) then begin
  aTrace('audio',[1,2,length(result) div 2],result);
 end;

end;

end.
