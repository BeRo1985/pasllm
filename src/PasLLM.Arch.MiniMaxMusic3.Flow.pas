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
unit PasLLM.Arch.MiniMaxMusic3.Flow;
{$i PasLLM.inc}

interface

uses PasMP,PasLLM.Types,PasLLM.Backend.Vulkan;

type TPasLLMMiniMaxFlowCheckCancelled=procedure of object;

// Align a window of 2048-wide projected frames to the latent timeline.
function PasLLMMiniMaxResampleCondition(const aProjected:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;

function PasLLMMiniMaxFlow(const aRoot:string;const aHidden:TPasLLMFloatDynamicArray;
                           const aSteps:TPasLLMInt32;const aSeed:TPasLLMUInt64;
                           const aPool:TPasMP;const aGPU:TPasLLMBackendVulkan;
                           const aProgress:TPasLLMCountProgress;
                           const aCheckCancelled:TPasLLMMiniMaxFlowCheckCancelled=nil):TPasLLMFloatDynamicArrayDynamicArray;

implementation

uses SysUtils,Classes,Math,PasLLM.SafeTensors,PasLLM.Backend.GPU,PasLLM.Arch.ACEStep.Condition.Layers,
     PasLLM.Arch.ACEStep.Condition.GPU,PasLLM.Arch.ACEStep.VAE,PasLLM.Arch.HeartMuLa.Transformer;

const HiddenWidth=4096;
      HiddenLayers=8;
      FrameWidth=HiddenWidth*HiddenLayers;
      ModelWidth=2048;
      Channels=128;
      JoinedWidth=ModelWidth+(2*Channels);
      FeedWidth=8192;
      HeadWidth=64;
      RotaryWidth=32;
      WindowFrames=200;
      WindowHop=100;
      CarryLength=172;
      NormEpsilon:TPasLLMDouble=1e-5;
      OverlapEpsilon:TPasLLMFloat=1e-6;
      Guidance:TPasLLMFloat=1.7;
      TwoPi:TPasLLMFloat=6.2831853071795864769;

type { TPasLLMMiniMaxMatrix }
     TPasLLMMiniMaxMatrix=class
      private
       fTensor:TPasLLMSafeTensorsTensor;
       fWidth:TPasLLMInt32;
       {$if defined(CPU64)}
       fHost:TPasLLMFloatDynamicArray;
       {$ifend}
       fDevice:TPasLLMGPUBuffer;
      public
       constructor Create(const aTensor:TPasLLMSafeTensorsTensor;const aWidth:TPasLLMInt32);
       destructor Destroy; override;
       function Project(const aOps:TPasLLMCondLayers;const aInput:TPasLLMCondTensor):TPasLLMCondTensor;
     end;

     TPasLLMMiniMaxAffine=record
      Matrix:TPasLLMMiniMaxMatrix;
      Bias:TPasLLMFloatDynamicArray;
     end;

     TPasLLMMiniMaxNorm=record
      Weight:TPasLLMFloatDynamicArray;
      Bias:TPasLLMFloatDynamicArray;
     end;

     TPasLLMMiniMaxFlowBlock=record
      Norm1:TPasLLMMiniMaxNorm;
      Norm2:TPasLLMMiniMaxNorm;
      Query:TPasLLMMiniMaxMatrix;
      Key:TPasLLMMiniMaxMatrix;
      Value:TPasLLMMiniMaxMatrix;
      Output:TPasLLMMiniMaxMatrix;
      FeedIn:TPasLLMMiniMaxAffine;
      FeedOut:TPasLLMMiniMaxAffine;
     end;
     PPasLLMMiniMaxFlowBlock=^TPasLLMMiniMaxFlowBlock;

     { TPasLLMMiniMaxFlowModel }
     TPasLLMMiniMaxFlowModel=class
      private
       fCondition:TPasLLMSafeTensorsCheckpoint;
       fTransformer:TPasLLMSafeTensorsCheckpoint;
       fMatrices:TList;
       fOps:TPasLLMCondLayers;
       fGPU:TPasLLMCondLayersGPU;
       fCheckCancelled:TPasLLMMiniMaxFlowCheckCancelled;
       fMix:TPasLLMFloatDynamicArray;
       fScale:TPasLLMFloatDynamicArray;
       fFrequencies:TPasLLMFloatDynamicArray;
       fConv:TPasLLMMiniMaxAffine;
       fTimeIn:TPasLLMMiniMaxAffine;
       fTimeOut:TPasLLMMiniMaxAffine;
       fPre:TPasLLMMiniMaxMatrix;
       fInput:TPasLLMMiniMaxMatrix;
       fOutput:TPasLLMMiniMaxMatrix;
       fPost:TPasLLMMiniMaxMatrix;
       fBlocks:array[0..35] of TPasLLMMiniMaxFlowBlock;
       function Block(const aInput,aRotary:TPasLLMFloatDynamicArray;const aLayer:TPasLLMMiniMaxFlowBlock):TPasLLMFloatDynamicArray;
      public
       constructor Create(const aRoot:string;const aPool:TPasMP;const aGPU:TPasLLMBackendVulkan;
                          const aCheckCancelled:TPasLLMMiniMaxFlowCheckCancelled);
       destructor Destroy; override;
       function Condition(const aHidden:TPasLLMFloatDynamicArray;const aFirst,aFrames:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function Estimate(const aLatent,aCond,aRotary:TPasLLMFloatDynamicArray;const aTime:TPasLLMFloat):TPasLLMFloatDynamicArray;
     end;

{ TPasLLMMiniMaxMatrix }

constructor TPasLLMMiniMaxMatrix.Create(const aTensor:TPasLLMSafeTensorsTensor;const aWidth:TPasLLMInt32);
begin

 inherited Create;

 fTensor:=aTensor;
 fWidth:=aWidth;

end;

destructor TPasLLMMiniMaxMatrix.Destroy;
begin

 FreeAndNil(fDevice);

 inherited Destroy;

end;

function TPasLLMMiniMaxMatrix.Project(const aOps:TPasLLMCondLayers;const aInput:TPasLLMCondTensor):TPasLLMCondTensor;
var Weight:TPasLLMCondTensor;
    Host:TPasLLMFloatDynamicArray;
    GPU:TPasLLMCondLayersGPU;
    Context:TPasLLMGPUContext;
    Bytes:TPasLLMSizeInt;
begin

 Weight:=Default(TPasLLMCondTensor);
 if aOps is TPasLLMCondLayersGPU then begin

  GPU:=TPasLLMCondLayersGPU(aOps);
  Context:=GPU.Backend.GPUContext;

  // Keep large matrices in device memory when there is room for the activations.
  if not assigned(fDevice) then begin
   Host:=fTensor.ReadAsFloats;
   Bytes:=length(Host)*SizeOf(TPasLLMFloat);

   if Context.CanCacheDeviceBuffer(Bytes) then begin
    fDevice:=Context.TryAllocateDeviceBuffer(Bytes);
   end;

   if assigned(fDevice) then begin
    Context.WriteBuffer(fDevice,0,Pointer(Host),Bytes);
   end else begin
    Weight:=GPU.Load(Host,fWidth);
   end;
  end;

  if assigned(fDevice) then begin
   Weight.Buffer:=fDevice;
   Weight.Width:=fWidth;
   Weight.Rows:=fTensor.CountElements div fWidth;
  end;

  if aInput.Rows=1 then begin
   result:=GPU.ProjectVector(aInput,Weight);
  end else begin
   result:=GPU.Project(aInput,Weight);
  end;

 end else begin

  // On 32-bit targets the full 9-GiB checkpoint exceeds the address space.
  {$if defined(CPU64)}
  if length(fHost)=0 then begin
   fHost:=fTensor.ReadAsFloats;
  end;
  Host:=fHost;
  {$else}
  Host:=fTensor.ReadAsFloats;
  {$ifend}
  result:=aOps.Project(aInput,aOps.Load(Host,fWidth));

 end;

end;

{ TPasLLMMiniMaxFlowModel }

constructor TPasLLMMiniMaxFlowModel.Create(const aRoot:string;const aPool:TPasMP;const aGPU:TPasLLMBackendVulkan;
                                           const aCheckCancelled:TPasLLMMiniMaxFlowCheckCancelled);
var Checkpoint:TPasLLMSafeTensorsCheckpoint;
    Prefix,Root:string;
    Index:TPasLLMInt32;
    Maximum,Sum:TPasLLMDouble;
    Layer:PPasLLMMiniMaxFlowBlock;
    Weight:PPasLLMFloat;

 function Tensor(const aName:string;const aShape:array of TPasLLMInt32):TPasLLMSafeTensorsTensor;
 var Axis:TPasLLMInt32;
 begin

  result:=Checkpoint.Find(aName);
  if (not assigned(result)) or (length(result.Shape)<>length(aShape)) then begin
   raise EReadError.Create('Missing or incompatible MiniMax Music 3 tensor '+aName);
  end;

  for Axis:=0 to length(aShape)-1 do begin
   if result.Shape[Axis]<>aShape[Axis] then begin
    raise EReadError.Create('Incompatible MiniMax Music 3 tensor shape for '+aName);
   end;
  end;

 end;

 function Matrix(const aName:string;const aShape:array of TPasLLMInt32):TPasLLMMiniMaxMatrix;
 var Source:TPasLLMSafeTensorsTensor;
 begin
  Source:=Tensor(aName,aShape);
  result:=TPasLLMMiniMaxMatrix.Create(Source,Source.CountElements div aShape[0]);
  fMatrices.Add(result);
 end;

 function Affine(const aName:string;const aRows,aColumns:TPasLLMInt32):TPasLLMMiniMaxAffine;
 begin
  result.Matrix:=Matrix(aName+'.weight',[aRows,aColumns]);
  result.Bias:=Tensor(aName+'.bias',[aRows]).ReadAsFloats;
 end;

 function Norm(const aName:string):TPasLLMMiniMaxNorm;
 begin
  result.Weight:=Tensor(aName+'.weight',[ModelWidth]).ReadAsFloats;
  result.Bias:=Tensor(aName+'.bias',[ModelWidth]).ReadAsFloats;
 end;

begin

 inherited Create;

 // Select the execution backend used for all matrices.
 fCheckCancelled:=aCheckCancelled;
 if assigned(aGPU) then begin
  fGPU:=TPasLLMCondLayersGPU.Create(aGPU,aPool);
  fOps:=fGPU;
 end else begin
  fOps:=TPasLLMCondLayers.Create(aPool);
 end;

 // Register the conditioning convolution and the mixture of language-model layers.
 fMatrices:=TList.Create;
 Root:=IncludeTrailingPathDelimiter(aRoot);
 fCondition:=TPasLLMSafeTensorsCheckpoint.Create(Root+'condition_encoder/diffusion_pytorch_model.safetensors');
 Checkpoint:=fCondition;
 fConv.Matrix:=Matrix('proj.weight',[ModelWidth,HiddenWidth,3]);
 fConv.Bias:=Tensor('proj.bias',[ModelWidth]).ReadAsFloats;
 fMix:=Tensor('layer_weight_logits',[HiddenLayers]).ReadAsFloats;
 fScale:=Tensor('layer_scale',[1]).ReadAsFloats;

 // Subtract the largest learned logit before evaluating the softmax.
 Maximum:=MaxValue(fMix);
 Sum:=0.0;
 for Index:=0 to HiddenLayers-1 do begin
  Weight:=@fMix[Index];
  Weight^:=exp(Weight^-Maximum);
  Sum:=Sum+Weight^;
 end;

 for Index:=0 to HiddenLayers-1 do begin
  Weight:=@fMix[Index];
  Weight^:=Weight^/Sum;
 end;

 // Keep matrix descriptors until their first projection on the selected device.
 fTransformer:=TPasLLMSafeTensorsCheckpoint.Create(Root+'transformer/diffusion_pytorch_model.safetensors.index.json');
 Checkpoint:=fTransformer;
 fPre:=Matrix('preprocess_conv.weight',[JoinedWidth,JoinedWidth,1]);
 fInput:=Matrix('proj_in.weight',[ModelWidth,JoinedWidth]);
 fFrequencies:=Tensor('time_proj.weight',[128,1]).ReadAsFloats;
 fTimeIn:=Affine('time_embed.linear_1',ModelWidth,256);
 fTimeOut:=Affine('time_embed.linear_2',ModelWidth,ModelWidth);
 fOutput:=Matrix('proj_out.weight',[Channels,ModelWidth]);
 fPost:=Matrix('postprocess_conv.weight',[Channels,Channels,1]);

 for Index:=0 to length(fBlocks)-1 do begin
  Layer:=@fBlocks[Index];
  Prefix:='transformer_blocks.'+IntToStr(Index)+'.';
  Layer^.Norm1:=Norm(Prefix+'norm1');
  Layer^.Query:=Matrix(Prefix+'attn.to_q.weight',[ModelWidth,ModelWidth]);
  Layer^.Key:=Matrix(Prefix+'attn.to_k.weight',[ModelWidth,ModelWidth]);
  Layer^.Value:=Matrix(Prefix+'attn.to_v.weight',[ModelWidth,ModelWidth]);
  Layer^.Output:=Matrix(Prefix+'attn.to_out.0.weight',[ModelWidth,ModelWidth]);
  Layer^.Norm2:=Norm(Prefix+'norm2');
  Layer^.FeedIn:=Affine(Prefix+'ff_in',FeedWidth*2,ModelWidth);
  Layer^.FeedOut:=Affine(Prefix+'ff_out',ModelWidth,FeedWidth);
 end;

end;

destructor TPasLLMMiniMaxFlowModel.Destroy;
var Index:TPasLLMInt32;
    Matrix:TPasLLMMiniMaxMatrix;
begin

 if assigned(fGPU) then begin
  fGPU.ReleasePacked(self);
 end;

 if assigned(fMatrices) then begin
  for Index:=fMatrices.Count-1 downto 0 do begin
   Matrix:=TPasLLMMiniMaxMatrix(fMatrices[Index]);
   FreeAndNil(Matrix);
  end;

  FreeAndNil(fMatrices);
 end;

 FreeAndNil(fTransformer);
 FreeAndNil(fCondition);
 FreeAndNil(fOps);

 inherited Destroy;

end;

procedure AddBias(var aValues:TPasLLMFloatDynamicArray;const aBias:TPasLLMFloatDynamicArray);
var Row,Column,Width:TPasLLMInt32;
    Value:PPasLLMFloat;
begin
 Width:=length(aBias);
 for Row:=0 to (length(aValues) div Width)-1 do begin
  for Column:=0 to Width-1 do begin
   Value:=@aValues[(Row*Width)+Column];
   Value^:=Value^+aBias[Column];
  end;
 end;
end;

function PasLLMMiniMaxResampleCondition(const aProjected:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Frames,Rows,Frame,Source:TPasLLMInt32;
    Scale:TPasLLMFloat;
begin

 if (length(aProjected)=0) or (length(aProjected)>(WindowFrames*ModelWidth)) or
    ((length(aProjected) mod ModelWidth)<>0) then begin
  raise EArgumentException.Create('Invalid MiniMax Music 3 projected conditioning window');
 end;

 // Resample the 24-kHz/hop-960 timeline to 44.1 kHz/hop 512. Nearest indexing
 // multiplies by a float32 scale, including its rounding at exact frame boundaries.
 Frames:=length(aProjected) div ModelWidth;
 Rows:=(Frames*441) div 128;
 Scale:=TPasLLMFloat(Frames)/TPasLLMFloat(Rows);
 result:=nil;
 SetLength(result,Rows*ModelWidth);
 for Frame:=0 to Rows-1 do begin
  Source:=trunc(TPasLLMFloat(Frame*Scale));
  Move(aProjected[Source*ModelWidth],result[Frame*ModelWidth],ModelWidth*SizeOf(TPasLLMFloat));
 end;

end;

function TPasLLMMiniMaxFlowModel.Condition(const aHidden:TPasLLMFloatDynamicArray;const aFirst,aFrames:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Frame,Layer,Column,Tap,Source:TPasLLMInt32;
    Mixed,Patch,Projected:TPasLLMFloatDynamicArray;
    Total:TPasLLMFloat;
    Offset:TPasLLMSizeInt;
begin

 // Combine the eight intermediate language-model outputs for each frame.
 SetLength(Mixed,aFrames*HiddenWidth);
 for Frame:=0 to aFrames-1 do begin
  Offset:=TPasLLMSizeInt(aFirst+Frame)*FrameWidth;
  for Column:=0 to HiddenWidth-1 do begin
   Total:=0.0;
   for Layer:=0 to HiddenLayers-1 do begin
    Total:=Total+(aHidden[(Offset+(Layer*HiddenWidth))+Column]*fMix[Layer]);
   end;
   Mixed[(Frame*HiddenWidth)+Column]:=Total*fScale[0];
  end;
 end;

 // The convolution stores the three neighboring taps together for each input channel.
 SetLength(Patch,(aFrames*HiddenWidth)*3);
 for Frame:=0 to aFrames-1 do begin
  for Tap:=0 to 2 do begin
   Source:=(Frame+Tap)-1;
   if (Source>=0) and (Source<aFrames) then begin
    for Column:=0 to HiddenWidth-1 do begin
     Patch[(((Frame*HiddenWidth)+Column)*3)+Tap]:=Mixed[(Source*HiddenWidth)+Column];
    end;
   end;
  end;
 end;

 fOps.BeginLayer;
 try
  Projected:=fOps.Read(fConv.Matrix.Project(fOps,fOps.Load(Patch,HiddenWidth*3)));
 finally
  fOps.EndLayer;
 end;
 AddBias(Projected,fConv.Bias);
 result:=PasLLMMiniMaxResampleCondition(Projected);

end;

function LayerNorm(const aValues:TPasLLMFloatDynamicArray;const aNorm:TPasLLMMiniMaxNorm):TPasLLMFloatDynamicArray;
var Row,Column,Offset:TPasLLMInt32;
    Mean,Variance,Factor:TPasLLMDouble;
begin

 result:=nil;
 SetLength(result,length(aValues));
 for Row:=0 to (length(aValues) div ModelWidth)-1 do begin
  Offset:=Row*ModelWidth;
  Mean:=0.0;
  for Column:=0 to ModelWidth-1 do begin
   Mean:=Mean+aValues[Offset+Column];
  end;
  Mean:=Mean/ModelWidth;

  Variance:=0.0;
  for Column:=0 to ModelWidth-1 do begin
   Variance:=Variance+sqr(aValues[Offset+Column]-Mean);
  end;
  Factor:=1.0/sqrt((Variance/ModelWidth)+NormEpsilon);

  for Column:=0 to ModelWidth-1 do begin
   result[Offset+Column]:=(((aValues[Offset+Column]-Mean)*Factor)*aNorm.Weight[Column])+aNorm.Bias[Column];
  end;
 end;

end;

function RotaryTable(const aRows:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Row,Column,Offset:TPasLLMInt32;
    Frequency,Angle:TPasLLMFloat;
begin
 result:=nil;
 SetLength(result,aRows*RotaryWidth);
 for Column:=0 to (RotaryWidth div 2)-1 do begin
  Frequency:=1.0/Power(10000.0,(2.0*Column)/RotaryWidth);
  for Row:=0 to aRows-1 do begin
   Angle:=Row*Frequency;
   Offset:=(Row*RotaryWidth)+Column;
   result[Offset]:=cos(Angle);
   result[Offset+(RotaryWidth div 2)]:=sin(Angle);
  end;
 end;
end;

procedure Rotate(var aValues:TPasLLMFloatDynamicArray;const aTable:TPasLLMFloatDynamicArray);
var Row,Head,Column,Offset,First,Second:TPasLLMInt32;
    Cosine,Sine,FirstValue,SecondValue:TPasLLMFloat;
    FirstTarget,SecondTarget:PPasLLMFloat;
begin

 // The upper 32 coordinates of each 64-wide attention head retain their values.
 for Row:=0 to (length(aValues) div ModelWidth)-1 do begin
  for Head:=0 to (ModelWidth div HeadWidth)-1 do begin
   for Column:=0 to (RotaryWidth div 2)-1 do begin
    Offset:=(Row*RotaryWidth)+Column;
    Cosine:=aTable[Offset];
    Sine:=aTable[Offset+(RotaryWidth div 2)];

    First:=((Row*ModelWidth)+(Head*HeadWidth))+Column;
    Second:=First+(RotaryWidth div 2);
    FirstTarget:=@aValues[First];
    SecondTarget:=@aValues[Second];
    FirstValue:=FirstTarget^;
    SecondValue:=SecondTarget^;
    FirstTarget^:=(FirstValue*Cosine)-(SecondValue*Sine);
    SecondTarget^:=(SecondValue*Cosine)+(FirstValue*Sine);
   end;
  end;
 end;

end;

function SiLU(const aValue:TPasLLMFloat):TPasLLMFloat;
var Exponent:TPasLLMFloat;
begin
 // Use a nonpositive exponent on each side of zero.
 if aValue<0.0 then begin
  Exponent:=exp(aValue);
  result:=(aValue*Exponent)/(1.0+Exponent);
 end else begin
  result:=aValue/(1.0+exp(-aValue));
 end;
end;

function TPasLLMMiniMaxFlowModel.Block(const aInput,aRotary:TPasLLMFloatDynamicArray;
                                       const aLayer:TPasLLMMiniMaxFlowBlock):TPasLLMFloatDynamicArray;
var Normal,Query,Key,Value,Attention,Feed,Biased:TPasLLMCondTensor;
    Q,K,Residual,PackedValues,Gated,Delta:TPasLLMFloatDynamicArray;
    Row,Column,Index,Offset:TPasLLMInt32;
    Up,Gate:TPasLLMFloat;
    Target:PPasLLMFloat;
begin

 fOps.BeginLayer;
 try

  // Keep the query projection as scratch space after rotating its host copy.
  Normal:=fOps.Load(LayerNorm(aInput,aLayer.Norm1),ModelWidth);
  Attention:=aLayer.Query.Project(fOps,Normal);
  Q:=fOps.Read(Attention);
  K:=fOps.Read(aLayer.Key.Project(fOps,Normal));
  Value:=aLayer.Value.Project(fOps,Normal);

  // All positions, including the time token, see the whole window.
  Rotate(Q,aRotary);
  Rotate(K,aRotary);
  if assigned(fGPU) then begin
   Query:=fOps.Load(Q,ModelWidth);
   Key:=fOps.Load(K,ModelWidth);
   fGPU.Backend.DispatchKernel('attention',[TPasLLMGPUBuffer(Query.Buffer),TPasLLMGPUBuffer(Key.Buffer),
                                            TPasLLMGPUBuffer(Value.Buffer),TPasLLMGPUBuffer(Attention.Buffer)],
                               ['headDim','queryHeads','keyValueHeads','maximumSequenceLength','columns',
                                'qStride','kStride','vStride','yStride'],
                               [HeadWidth,ModelWidth div HeadWidth,ModelWidth div HeadWidth,Query.Rows,Query.Rows,
                                ModelWidth,ModelWidth,ModelWidth,ModelWidth],ModelWidth div HeadWidth,Query.Rows);
  end else begin
   Attention:=fOps.Load(HeartAttention(Q,K,Value.Values,ModelWidth,ModelWidth,HeadWidth,Value.Rows,0,false),ModelWidth);
  end;

  // The first residual is the input to the feed-forward normalization.
  Residual:=fOps.Read(aLayer.Output.Project(fOps,Attention));
  for Index:=0 to length(Residual)-1 do begin
   Target:=@Residual[Index];
   Target^:=Target^+aInput[Index];
  end;

  // Project both halves of the feed-forward gate together.
  Normal:=fOps.Load(LayerNorm(Residual,aLayer.Norm2),ModelWidth);
  Feed:=aLayer.FeedIn.Matrix.Project(fOps,Normal);
  if assigned(fGPU) then begin

   // Each row holds the up projection followed by the SiLU gate. Reuse its device
   // buffer for the narrower result after adding the bias out of place.
   Biased:=fOps.Combine(Feed,fGPU.LoadWeight(aLayer.FeedIn.Bias,2*FeedWidth,self),false);
   Feed.Width:=FeedWidth;
   fGPU.Backend.DispatchKernel('gated',[TPasLLMGPUBuffer(Biased.Buffer),TPasLLMGPUBuffer(Biased.Buffer),
                                        TPasLLMGPUBuffer(Feed.Buffer)],
                               ['count','rows','aOffset','aCount1','aCount2','aStride1','bCount1','bCount2',
                                'bStride1','yCount1','yCount2','yStride1'],
                               [FeedWidth,Feed.Rows,FeedWidth,Feed.Rows,1,2*FeedWidth,Feed.Rows,1,
                                2*FeedWidth,Feed.Rows,1,FeedWidth],(FeedWidth+255) div 256,Feed.Rows);

  end else begin

   PackedValues:=fOps.Read(Feed);
   SetLength(Gated,Feed.Rows*FeedWidth);
   for Row:=0 to Feed.Rows-1 do begin
    Offset:=(Row*FeedWidth)*2;
    for Column:=0 to FeedWidth-1 do begin
     Up:=PackedValues[Offset+Column]+aLayer.FeedIn.Bias[Column];
     Gate:=PackedValues[(Offset+FeedWidth)+Column]+aLayer.FeedIn.Bias[FeedWidth+Column];
     Gated[(Row*FeedWidth)+Column]:=Up*SiLU(Gate);
    end;
   end;
   Feed:=fOps.Load(Gated,FeedWidth);

  end;

  // Restore the model width and add the second residual.
  Delta:=fOps.Read(aLayer.FeedOut.Matrix.Project(fOps,Feed));
  AddBias(Delta,aLayer.FeedOut.Bias);
  for Index:=0 to length(Delta)-1 do begin
   Target:=@Delta[Index];
   Target^:=Target^+Residual[Index];
  end;
  result:=Delta;

 finally
  fOps.EndLayer;
 end;

end;

function TPasLLMMiniMaxFlowModel.Estimate(const aLatent,aCond,aRotary:TPasLLMFloatDynamicArray;
                                          const aTime:TPasLLMFloat):TPasLLMFloatDynamicArray;
var Rows,Row,Column,Index:TPasLLMInt32;
    Input,Projected,Hidden,Fourier,Time,Values:TPasLLMFloatDynamicArray;
    X,Y:TPasLLMCondTensor;
    Angle:TPasLLMFloat;
    Target:PPasLLMFloat;
begin

 // Concatenate the latent, the zero audio prompt, and the aligned conditioning.
 Rows:=length(aLatent) div Channels;
 SetLength(Input,Rows*JoinedWidth);
 for Row:=0 to Rows-1 do begin
  for Column:=0 to Channels-1 do begin
   Input[(Row*JoinedWidth)+Column]:=aLatent[(Column*Rows)+Row];
  end;
  Move(aCond[Row*ModelWidth],Input[(Row*JoinedWidth)+(2*Channels)],ModelWidth*SizeOf(TPasLLMFloat));
 end;

 fOps.BeginLayer;
 try

  // Both pointwise convolutions in the estimator are residual projections.
  X:=fOps.Load(Input,JoinedWidth);
  Y:=fPre.Project(fOps,X);
  Projected:=fOps.Read(fInput.Project(fOps,fOps.Combine(X,Y,false)));

  // Fourier features and two learned projections produce one time token.
  SetLength(Fourier,256);
  for Column:=0 to 127 do begin
   Angle:=(TwoPi*aTime)*fFrequencies[Column];
   Fourier[Column]:=cos(Angle);
   Fourier[128+Column]:=sin(Angle);
  end;

  Time:=fOps.Read(fTimeIn.Matrix.Project(fOps,fOps.Load(Fourier,256)));
  AddBias(Time,fTimeIn.Bias);
  for Column:=0 to ModelWidth-1 do begin
   Target:=@Time[Column];
   Target^:=SiLU(Target^);
  end;

  Time:=fOps.Read(fTimeOut.Matrix.Project(fOps,fOps.Load(Time,ModelWidth)));
  AddBias(Time,fTimeOut.Bias);
 finally
  fOps.EndLayer;
 end;

 // The time token participates in every attention block at sequence position zero.
 SetLength(Hidden,(Rows+1)*ModelWidth);
 Move(Time[0],Hidden[0],ModelWidth*SizeOf(TPasLLMFloat));
 Move(Projected[0],Hidden[ModelWidth],(Rows*ModelWidth)*SizeOf(TPasLLMFloat));
 for Index:=0 to length(fBlocks)-1 do begin
  if assigned(fCheckCancelled) then begin
   fCheckCancelled;
  end;
  Hidden:=Block(Hidden,aRotary,fBlocks[Index]);
 end;

 // Remove the time token and apply the final pointwise residual.
 fOps.BeginLayer;
 try
  X:=fOutput.Project(fOps,fOps.Load(copy(Hidden,ModelWidth,Rows*ModelWidth),ModelWidth));
  Y:=fPost.Project(fOps,X);
  Values:=fOps.Read(fOps.Combine(X,Y,false));
 finally
  fOps.EndLayer;
 end;

 // The solver and vocoder exchange channel-major latent windows.
 result:=nil;
 SetLength(result,Rows*Channels);
 for Column:=0 to Channels-1 do begin
  for Row:=0 to Rows-1 do begin
   result[(Column*Rows)+Row]:=Values[(Row*Channels)+Column];
  end;
 end;

end;

function PasLLMMiniMaxFlow(const aRoot:string;const aHidden:TPasLLMFloatDynamicArray;
                           const aSteps:TPasLLMInt32;const aSeed:TPasLLMUInt64;
                           const aPool:TPasMP;const aGPU:TPasLLMBackendVulkan;
                           const aProgress:TPasLLMCountProgress;
                           const aCheckCancelled:TPasLLMMiniMaxFlowCheckCancelled):TPasLLMFloatDynamicArrayDynamicArray;
var Model:TPasLLMMiniMaxFlowModel;
    Frames,Chunks,Chunk,First,Rows,PriorRows,CarryStart,Overlap:TPasLLMInt32;
    Step,Channel,Row,Offset,Index:TPasLLMInt32;
    State:TPasLLMUInt64;
    Time,NextTime,Delta,Weight,BaseVelocity:TPasLLMFloat;
    Cond,PriorCond,Empty,Noise,Latent,Rotary,Conditional,Unconditional:TPasLLMFloatDynamicArray;
    Target:PPasLLMFloat;
    Previous:TPasLLMFloatDynamicArray;
begin

 // Shapes of each bounded window fit Int32. Validate the full stream separately.
 if (aSteps<1) or (length(aHidden)=0) or ((length(aHidden) mod FrameWidth)<>0) then begin
  raise EArgumentException.Create('Invalid MiniMax Music 3 flow input');
 end;
 {$if defined(CPU64)}
 if (length(aHidden) div FrameWidth)>High(TPasLLMInt32) then begin
  raise EArgumentException.Create('Too many MiniMax Music 3 language-model frames');
 end;
 {$ifend}
 Frames:=length(aHidden) div FrameWidth;
 Chunks:=max(1,(Frames-1) div WindowHop);
 if (TPasLLMInt64(Chunks)*aSteps)>High(TPasLLMInt32) then begin
  raise EArgumentException.Create('Too many MiniMax Music 3 diffusion steps');
 end;

 result:=nil;
 SetLength(result,Chunks);
 State:=aSeed;
 PriorRows:=0;
 PriorCond:=nil;
 Model:=TPasLLMMiniMaxFlowModel.Create(aRoot,aPool,aGPU,aCheckCancelled);
 try
  for Chunk:=0 to Chunks-1 do begin

   // Align each window independently, including the shorter final window.
   First:=Chunk*WindowHop;
   Cond:=Model.Condition(aHidden,First,min(WindowFrames,Frames-First));
   Rows:=length(Cond) div ModelWidth;
   Rotary:=RotaryTable(Rows+1);
   SetLength(Empty,Rows*ModelWidth);

   // Carry only the leading half of the shared region into the new window.
   CarryStart:=max(0,PriorRows-(2*CarryLength));
   Overlap:=min(Rows,max(0,(PriorRows-CarryLength)-CarryStart));
   if Overlap>0 then begin
    Previous:=result[Chunk-1];
    Move(PriorCond[CarryStart*ModelWidth],Cond[0],(Overlap*ModelWidth)*SizeOf(TPasLLMFloat));
   end;

   // Remember the initial noise over the overlap throughout all solver steps.
   SetLength(Noise,Rows*Channels);
   PasLLMFillNormalNoise(Noise,State);
   Latent:=copy(Noise);
   Time:=0.0;

   for Step:=0 to aSteps-1 do begin

    Weight:=1.0-((1.0-OverlapEpsilon)*Time);
    if Overlap>0 then begin
     for Channel:=0 to Channels-1 do begin
      Offset:=Channel*Rows;
      for Row:=0 to Overlap-1 do begin
       Latent[Offset+Row]:=(Weight*Noise[Offset+Row])+
                           (Time*Previous[((Channel*PriorRows)+CarryStart)+Row]);
      end;
     end;
    end;

    // The classifier-free branches share their latent and flow-matching timestep.
    Conditional:=Model.Estimate(Latent,Cond,Rotary,Time);
    Unconditional:=Model.Estimate(Latent,Empty,Rotary,Time);

    // Integrate the guided velocity over the scheduler's inverted sigma interval.
    NextTime:=1.0-TPasLLMFloat(((aSteps-Step)-1)/TPasLLMDouble(aSteps));
    Delta:=NextTime-Time;
    for Index:=0 to length(Latent)-1 do begin
     Target:=@Latent[Index];
     BaseVelocity:=Unconditional[Index];
     Target^:=Target^+(Delta*(BaseVelocity+(Guidance*(Conditional[Index]-BaseVelocity))));
    end;
    Time:=NextTime;

    if assigned(aProgress) then begin
     aProgress(((Chunk*aSteps)+Step)+1,Chunks*aSteps);
    end;

   end;

   // Restore the prompt exactly before extracting this window's outgoing carry.
   if Overlap>0 then begin
    for Channel:=0 to Channels-1 do begin
     Move(Previous[(Channel*PriorRows)+CarryStart],Latent[Channel*Rows],Overlap*SizeOf(TPasLLMFloat));
    end;
   end;

   result[Chunk]:=Latent;
   PriorCond:=Cond;
   PriorRows:=Rows;

  end;
 finally
  FreeAndNil(Model);
 end;

end;

end.
