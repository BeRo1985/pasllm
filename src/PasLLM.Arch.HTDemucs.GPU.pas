(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                        Version 2025-10-11-13-19-0000                       *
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
unit PasLLM.Arch.HTDemucs.GPU;
{$i PasLLM.inc}

interface

uses SysUtils,Classes,PasLLM.Types,PasLLM.Backend,PasLLM.Backend.GPU,PasLLM.Arch.HTDemucs,PasLLM.Arch.HTDemucs.Layers;

// Runs the separation ensemble with device layer placement.
type { TPasLLMHTDemucsGPU }
     TPasLLMHTDemucsGPU=class(TPasLLMHTDemucs)
      private
       fBackend:TPasLLMBackendGPU;
       fCompare:boolean;
       fDeviceMembers:TPasLLMInt32;
      protected
       function CreateLayers(const aFileName:string;const aMember:TPasLLMInt32):TPasLLMDemucsLayers; override;
       function Segment(const aLayers:TPasLLMDemucsLayers;const aAudio:TPasLLMFloatDynamicArray;const aPrefix:string;
                        const aTrace:TPasLLMHTDemucsTrace;const aDetailed:boolean):TPasLLMFloatDynamicArray; override;
      public
       // The caller owns the backend and its context for the lifetime of the separator.
       constructor Create(const aDirectory:string;const aBackend:TPasLLMBackendGPU;const aCompare:boolean=false;
                          const aDeviceMembers:TPasLLMInt32=TPasLLMOffload.AllLayers); reintroduce;
       destructor Destroy; override;
     end;

implementation

uses Math,PasLLM.Arch.HTDemucs.Spectrum;

type TPasLLMDemucsDeviceTensor=record
      Buffer:TPasLLMGPUBuffer;
      Channels:TPasLLMInt32;
      Bins:TPasLLMInt32;
      Frames:TPasLLMInt32;
     end;

     TPasLLMDemucsElement=(GELU,Gate,Add,AddScaled,Normalize,Denormalize,GroupNorm,LayerNorm,Embed,Tokens,Grid);

     // Executes the time and frequency branches on the GPU.
     { TPasLLMDemucsDeviceLayers }
     TPasLLMDemucsDeviceLayers=class(TPasLLMDemucsLayers)
      private
       fBackend:TPasLLMBackendGPU;
       fContext:TPasLLMGPUContext;
       fTemps:TList;
       fFFTTables:TPasLLMFloatDynamicArray;
       fPositions:array[boolean] of TPasLLMDemucsTensor;
       function NewTensor(const aChannels,aBins,aFrames:TPasLLMInt32):TPasLLMDemucsDeviceTensor;
       procedure Trim(const aMark:TPasLLMInt32;const aKeep:array of TPasLLMDemucsDeviceTensor);
       function ConstantBuffer(const aValues:TPasLLMFloatDynamicArray):TPasLLMGPUBuffer;
       function Vector(const aName:string;const aCount:TPasLLMInt32):TPasLLMGPUBuffer;
       function Download(const aTensor:TPasLLMDemucsDeviceTensor):TPasLLMFloatDynamicArray;
       function Element(const aInput:TPasLLMDemucsDeviceTensor;const aOp:TPasLLMDemucsElement;
                        const aOther:TPasLLMGPUBuffer=nil;const aScale:TPasLLMGPUBuffer=nil;
                        const aBias:TPasLLMGPUBuffer=nil):TPasLLMDemucsDeviceTensor;
       procedure Matrix(const aLeft,aRight,aBias,aTarget:TPasLLMGPUBuffer;const aRows,aColumns,aDepth,
                        aLeftBase,aLeftRow,aLeftInner,aRightBase,aRightInner,aRightColumn,aTargetBase,aTargetRow,aBiasBase:TPasLLMInt32);
       function Project(const aInput:TPasLLMDemucsDeviceTensor;const aMatrix,aBias:string;const aPart:TPasLLMInt32=-1):TPasLLMDemucsDeviceTensor;
       function Linear(const aInput:TPasLLMDemucsDeviceTensor;const aName:string):TPasLLMDemucsDeviceTensor; reintroduce;
       function Conv(const aInput:TPasLLMDemucsDeviceTensor;const aName:string;const aFrequency:boolean;
                     const aStride,aDilation:TPasLLMInt32):TPasLLMDemucsDeviceTensor;
       function Expand(const aInput:TPasLLMDemucsDeviceTensor;const aName:string;const aFrequency:boolean;
                       const aLength:TPasLLMInt32):TPasLLMDemucsDeviceTensor;
       function Moments(const aInput:TPasLLMDemucsDeviceTensor;const aMode:TPasLLMInt32):TPasLLMDemucsDeviceTensor;
       function Norm(const aInput:TPasLLMDemucsDeviceTensor;const aName:string;const aLayer:boolean):TPasLLMDemucsDeviceTensor;
       function Residual(const aInput:TPasLLMDemucsDeviceTensor;const aName:string):TPasLLMDemucsDeviceTensor;
       function Encoder(const aInput:TPasLLMDemucsDeviceTensor;const aName:string;const aFrequency:boolean):TPasLLMDemucsDeviceTensor;
       function Decoder(const aInput,aSkip:TPasLLMDemucsDeviceTensor;const aName:string;const aFrequency,aLast:boolean;
                        const aLength:TPasLLMInt32;out aPre:TPasLLMDemucsDeviceTensor):TPasLLMDemucsDeviceTensor;
       function Attend(const aInput,aMemory:TPasLLMDemucsDeviceTensor;const aName:string):TPasLLMDemucsDeviceTensor;
       function TransformLayer(const aInput,aMemory:TPasLLMDemucsDeviceTensor;const aName:string;const aCross:boolean):TPasLLMDemucsDeviceTensor;
       function Positions(const aInput:TPasLLMDemucsDeviceTensor;const aBins:TPasLLMInt32;const aSpectral:boolean):TPasLLMDemucsDeviceTensor;
       function Fourier(const aInput:TPasLLMDemucsDeviceTensor;const aSamples:TPasLLMInt32;const aInverse:boolean):TPasLLMDemucsDeviceTensor;
      public
       constructor Create(const aFileName:string;const aBackend:TPasLLMBackendGPU); reintroduce;
       destructor Destroy; override;
       function Run(const aAudio:TPasLLMFloatDynamicArray;const aPrefix:string;const aTrace:TPasLLMHTDemucsTrace;
                    const aDetailed:boolean):TPasLLMFloatDynamicArray;
     end;

function Plane(const aTensor:TPasLLMDemucsDeviceTensor):TPasLLMInt32;
begin
 result:=aTensor.Bins*aTensor.Frames;
end;

function Groups(const aCount:TPasLLMInt32):TPasLLMUInt32;
begin
 result:=min(65535,(aCount+255) div 256);
end;

{ TPasLLMDemucsDeviceLayers }

// Bind the GPU backend and build the Fourier tables for the spectral branch.
constructor TPasLLMDemucsDeviceLayers.Create(const aFileName:string;const aBackend:TPasLLMBackendGPU);
// A full turn in radians.
const TwoPi:TPasLLMDouble=6.2831853071795864769;
var Index:TPasLLMInt32;
    Phase:TPasLLMFloat;
begin

 inherited Create(aFileName);
 fBackend:=aBackend;
 fContext:=fBackend.GPUContext;
 fTemps:=TList.Create;
 SetLength(fFFTTables,8192);

 for Index:=0 to 4095 do begin
  Phase:=Index*TPasLLMFloat(TwoPi/4096);
  fFFTTables[Index]:=0.5-(0.5*TPasLLMFloat(cos(Phase)));
 end;

 // Store the real and imaginary FFT twiddle factors after the window.
 for Index:=0 to 2047 do begin
  fFFTTables[4096+Index]:=cos((TwoPi*Index)/4096);
  fFFTTables[6144+Index]:=sin((TwoPi*Index)/4096);
 end;

end;

destructor TPasLLMDemucsDeviceLayers.Destroy;
begin
 if assigned(fTemps) then begin
  Trim(0,[]);
 end;
 FreeAndNil(fTemps);
 if assigned(fContext) then begin
  fContext.ReleaseWeights(self);
 end;
 inherited Destroy;
end;

// Allocate device storage for the specified tensor dimensions.
function TPasLLMDemucsDeviceLayers.NewTensor(const aChannels,aBins,aFrames:TPasLLMInt32):TPasLLMDemucsDeviceTensor;
var Count:TPasLLMInt64;
begin

 Count:=(TPasLLMInt64(aChannels)*aBins)*aFrames;

 if (((aChannels<=0) or (aBins<=0)) or (aFrames<=0)) or (Count>(high(TPasLLMInt32) div 4)) then begin
  raise EArgumentException.Create('Invalid device tensor extent');
 end;

 result.Channels:=aChannels;
 result.Bins:=aBins;
 result.Frames:=aFrames;
 result.Buffer:=fContext.AllocateBuffer(Count*4,TPasLLMGPUBufferUsage.DeviceLocal);

 try
  fTemps.Add(result.Buffer);
 except
  FreeAndNil(result.Buffer);
  raise;
 end;

end;

// Discard work buffers allocated in a completed layer, retaining its outputs and skips.
procedure TPasLLMDemucsDeviceLayers.Trim(const aMark:TPasLLMInt32;const aKeep:array of TPasLLMDemucsDeviceTensor);
var Index,Keep:TPasLLMInt32;
    Buffer:TPasLLMGPUBuffer;
    Retain:boolean;
begin

 for Index:=fTemps.Count-1 downto aMark do begin

  Buffer:=TPasLLMGPUBuffer(fTemps[Index]);
  Retain:=false;

  for Keep:=0 to length(aKeep)-1 do begin
   if aKeep[Keep].Buffer=Buffer then begin
    Retain:=true;
    break;
   end;
  end;

  if not Retain then begin
   fTemps.Delete(Index);
   FreeAndNil(Buffer);
  end;

 end;

end;

function TPasLLMDemucsDeviceLayers.ConstantBuffer(const aValues:TPasLLMFloatDynamicArray):TPasLLMGPUBuffer;
begin
 result:=fContext.GetWeight(@aValues[0],length(aValues)*SizeOf(TPasLLMFloat),self);
end;

function TPasLLMDemucsDeviceLayers.Vector(const aName:string;const aCount:TPasLLMInt32):TPasLLMGPUBuffer;
var Values:TPasLLMDemucsWeight;
begin
 Values:=Weight(aName);
 if length(Values.Data)<>aCount then begin
  raise EArgumentException.Create('Incompatible HTDemucs weight '+aName);
 end;
 result:=ConstantBuffer(Values.Data);
end;

function TPasLLMDemucsDeviceLayers.Download(const aTensor:TPasLLMDemucsDeviceTensor):TPasLLMFloatDynamicArray;
begin
 result:=nil;
 SetLength(result,aTensor.Channels*Plane(aTensor));
 fContext.ReadBuffer(aTensor.Buffer,0,@result[0],length(result)*4);
end;

// Dispatch the selected element-wise operation over the tensor.
function TPasLLMDemucsDeviceLayers.Element(const aInput:TPasLLMDemucsDeviceTensor;const aOp:TPasLLMDemucsElement;
                                           const aOther,aScale,aBias:TPasLLMGPUBuffer):TPasLLMDemucsDeviceTensor;
var Other,Scale,Bias:TPasLLMGPUBuffer;
    Count,Channels:TPasLLMInt32;
begin

 Other:=aOther;
 Scale:=aScale;
 Bias:=aBias;

 if not assigned(Other) then begin
  Other:=aInput.Buffer;
 end;

 if not assigned(Scale) then begin
  Scale:=aInput.Buffer;
 end;

 if not assigned(Bias) then begin
  Bias:=aInput.Buffer;
 end;

 // Derive the output shape for the requested elementwise operation.
 Channels:=aInput.Channels;

 if aOp=TPasLLMDemucsElement.Gate then begin
  if odd(Channels) then begin
   raise EArgumentException.Create('Expected two equal channel groups for GLU');
  end;

  Channels:=Channels div 2;
 end;

 if (aOp in [TPasLLMDemucsElement.Add,TPasLLMDemucsElement.AddScaled]) and
    ((not assigned(aOther)) or (aOther.Size<>aInput.Buffer.Size)) then begin
  raise EArgumentException.Create('Incompatible device residual');
 end;

 result:=NewTensor(Channels,aInput.Bins,aInput.Frames);
 Count:=Channels*Plane(result);
 fBackend.DispatchKernel('demucselement',[aInput.Buffer,Other,Scale,Bias,result.Buffer],['mode','count','channels','bins','frames'],
                   [ord(aOp),Count,Channels,result.Bins,result.Frames],Groups(Count));

end;

// Prepare the matrix values in the layout required for projection.
procedure TPasLLMDemucsDeviceLayers.Matrix(const aLeft,aRight,aBias,aTarget:TPasLLMGPUBuffer;const aRows,aColumns,aDepth,
                                           aLeftBase,aLeftRow,aLeftInner,aRightBase,aRightInner,aRightColumn,aTargetBase,aTargetRow,aBiasBase:TPasLLMInt32);
var Bias:TPasLLMGPUBuffer;

 // Verify that the tensor view fits its backing storage.
 procedure ValidateView(const aBuffer:TPasLLMGPUBuffer;const aBase,aHeight,aWidth,aRowStep,aColumnStep:TPasLLMInt32);
 var Last:TPasLLMInt64;
 begin
  Last:=(aBase+(TPasLLMInt64(aHeight-1)*aRowStep))+(TPasLLMInt64(aWidth-1)*aColumnStep);
  if (((((aBase<0) or (aHeight<1)) or (aWidth<1)) or (aRowStep<1)) or (aColumnStep<1)) or
     (TPasLLMUInt64(Last)>=TPasLLMUInt64(aBuffer.Size div SizeOf(TPasLLMFloat))) then begin
   raise EArgumentException.Create('Device matrix view exceeds its buffer');
  end;
 end;

begin

 ValidateView(aLeft,aLeftBase,aRows,aDepth,aLeftRow,aLeftInner);
 ValidateView(aRight,aRightBase,aDepth,aColumns,aRightInner,aRightColumn);
 ValidateView(aTarget,aTargetBase,aRows,aColumns,aTargetRow,1);
 Bias:=aBias;

 if assigned(Bias) then begin
  ValidateView(Bias,aBiasBase,1,aRows,1,1);
 end else begin
  Bias:=aLeft;
 end;

 fBackend.DispatchKernel('demucsmatrix',[aLeft,aRight,Bias,aTarget],
                   ['rows','columns','depth','leftBase','leftRow','leftInner','rightBase','rightInner','rightColumn',
                    'targetBase','targetRow','biasBase','useBias'],
                   [aRows,aColumns,aDepth,aLeftBase,aLeftRow,aLeftInner,aRightBase,aRightInner,aRightColumn,
                    aTargetBase,aTargetRow,aBiasBase,ord(assigned(aBias))],(aColumns+15) div 16,(aRows+15) div 16);

end;

// Project the channels through the learned weights.
function TPasLLMDemucsDeviceLayers.Project(const aInput:TPasLLMDemucsDeviceTensor;const aMatrix,aBias:string;
                                           const aPart:TPasLLMInt32):TPasLLMDemucsDeviceTensor;
var Weights:TPasLLMDemucsWeight;
    Rows,First,Columns:TPasLLMInt32;
    Bias:TPasLLMGPUBuffer;
begin

 Weights:=Weight(aMatrix);
 Rows:=Weights.Shape[0];

 if ((length(Weights.Shape)<2) or (Weights.Shape[1]<>aInput.Channels)) or (length(Weights.Data)<>(Rows*aInput.Channels)) then begin
  raise EArgumentException.Create('Incompatible device projection '+aMatrix);
 end;

 // Resolve the output channels and their bias.
 Bias:=Vector(aBias,Rows);
 First:=0;

 if aPart>=0 then begin

  if Rows<>(3*aInput.Channels) then begin
   raise EArgumentException.Create('Incompatible attention projection '+aMatrix);
  end;

  Rows:=aInput.Channels;
  First:=Rows*aPart;

 end;

 result:=NewTensor(Rows,aInput.Bins,aInput.Frames);
 Columns:=Plane(result);
 Matrix(ConstantBuffer(Weights.Data),aInput.Buffer,Bias,result.Buffer,Rows,Columns,aInput.Channels,
        First*aInput.Channels,aInput.Channels,1,0,Columns,1,0,Columns,First);

end;

function TPasLLMDemucsDeviceLayers.Linear(const aInput:TPasLLMDemucsDeviceTensor;const aName:string):TPasLLMDemucsDeviceTensor;
begin
 result:=Project(aInput,aName+'.weight',aName+'.bias');
end;

// Apply the convolution with the requested stride, dilation and padding.
function TPasLLMDemucsDeviceLayers.Conv(const aInput:TPasLLMDemucsDeviceTensor;const aName:string;const aFrequency:boolean;
                                        const aStride,aDilation:TPasLLMInt32):TPasLLMDemucsDeviceTensor;
// Maximum tile size for the device convolution.
const TileLimit=8192;
var Weights:TPasLLMDemucsWeight;
    Bias,Kernel:TPasLLMGPUBuffer;
    Columns:TPasLLMDemucsDeviceTensor;
    Mark,KernelBins,KernelFrames,StrideBins,StrideFrames,Inner,Start,Tile,Positions,Count:TPasLLMInt32;
begin

 Weights:=Weight(aName+'.weight');

 if (length(Weights.Shape)<3) or (Weights.Shape[1]<>aInput.Channels) then begin
  raise EArgumentException.Create('Incompatible device convolution '+aName);
 end;

 // Read the convolution's spatial kernel dimensions.
 KernelBins:=1;

 if length(Weights.Shape)=4 then begin
  KernelBins:=Weights.Shape[2];
 end;

 KernelFrames:=Weights.Shape[length(Weights.Shape)-1];

 if ((KernelBins=1) and (KernelFrames=1)) and (aStride=1) then begin
  result:=Linear(aInput,aName);
  exit;
 end;

 // Choose the stride along the frequency and time axes.
 StrideBins:=1;
 StrideFrames:=1;

 if aFrequency then begin
  StrideBins:=aStride;
 end else begin
  StrideFrames:=aStride;
 end;

 result:=NewTensor(Weights.Shape[0],(aInput.Bins+(StrideBins-1)) div StrideBins,(aInput.Frames+(StrideFrames-1)) div StrideFrames);
 Positions:=Plane(result);
 Inner:=(aInput.Channels*KernelBins)*KernelFrames;
 Bias:=Vector(aName+'.bias',result.Channels);
 Kernel:=ConstantBuffer(Weights.Data);

 // Limit the convolution columns even when the frequency grid spans hundreds of thousands of positions.
 Mark:=fTemps.Count;
 Columns:=NewTensor(Inner,1,min(TileLimit,Positions));
 Start:=0;

 while Start<Positions do begin
  Tile:=min(TileLimit,Positions-Start);
  Count:=Inner*Tile;
  fBackend.DispatchKernel('demucsgather',[aInput.Buffer,Columns.Buffer],
                    ['count','tile','start','bins','frames','outFrames','kernelBins','kernelFrames','strideBins',
                     'strideFrames','padBins','padFrames','dilation'],
                    [Count,Tile,Start,aInput.Bins,aInput.Frames,result.Frames,KernelBins,KernelFrames,StrideBins,StrideFrames,
                     (KernelBins div 2) div max(1,StrideBins div 2),((KernelFrames div 2)*aDilation) div max(1,StrideFrames div 2),
                     aDilation],Groups(Count));
  Matrix(Kernel,Columns.Buffer,Bias,result.Buffer,result.Channels,Tile,Inner,0,Inner,1,0,Tile,1,Start,Positions,0);
  inc(Start,Tile);
 end;

 Trim(Mark,[]);

end;

// Expand the packed values into the layout required by the next layer.
function TPasLLMDemucsDeviceLayers.Expand(const aInput:TPasLLMDemucsDeviceTensor;const aName:string;const aFrequency:boolean;
                                          const aLength:TPasLLMInt32):TPasLLMDemucsDeviceTensor;
var Weights:TPasLLMDemucsWeight;
    Expanded:TPasLLMDemucsDeviceTensor;
    Mark,Rows,Columns,Count:TPasLLMInt32;
begin

 Weights:=Weight(aName+'.weight');

 if ((length(Weights.Shape)<3) or (Weights.Shape[0]<>aInput.Channels)) or
    (length(Weights.Data)<>((8*aInput.Channels)*Weights.Shape[1])) then begin
  raise EArgumentException.Create('Incompatible device transposed convolution '+aName);
 end;

 if aFrequency then begin
  result:=NewTensor(Weights.Shape[1],aInput.Bins*4,aInput.Frames);
 end else begin
  result:=NewTensor(Weights.Shape[1],1,aLength);
 end;

 Mark:=fTemps.Count;
 Rows:=result.Channels*8;
 Columns:=Plane(aInput);
 Expanded:=NewTensor(Rows,1,Columns);
 Matrix(ConstantBuffer(Weights.Data),aInput.Buffer,nil,Expanded.Buffer,Rows,Columns,aInput.Channels,0,1,Rows,0,Columns,1,0,Columns,0);
 Count:=result.Channels*Plane(result);
 fBackend.DispatchKernel('demucsfold',[Expanded.Buffer,Vector(aName+'.bias',result.Channels),result.Buffer],
                   ['count','plane','outPlane','frames','frequency'],[Count,Columns,Plane(result),aInput.Frames,ord(aFrequency)],Groups(Count));
 Trim(Mark,[]);

end;

// Compute the mean and variance used for normalization.
function TPasLLMDemucsDeviceLayers.Moments(const aInput:TPasLLMDemucsDeviceTensor;const aMode:TPasLLMInt32):TPasLLMDemucsDeviceTensor;
var Population,Sets,Blocks,Mark:TPasLLMInt32;
    Partial:TPasLLMDemucsDeviceTensor;
begin

 Sets:=1;

 if aMode=1 then begin
  Sets:=aInput.Bins;
 end else if aMode=2 then begin
  Sets:=aInput.Frames;
 end;

 // Compute the number of values in each reduction group.
 Population:=(aInput.Channels*Plane(aInput)) div Sets;
 Blocks:=(Population+1023) div 1024;
 result:=NewTensor(2,1,Sets);
 Mark:=fTemps.Count;
 Partial:=NewTensor(2,Sets,Blocks);
 fBackend.DispatchKernel('demucsmoments',[aInput.Buffer,Partial.Buffer],['mode','frames','bins','population','blocks','finish'],
                   [aMode,aInput.Frames,aInput.Bins,Population,Blocks,0],Blocks,Sets);
 fBackend.DispatchKernel('demucsmoments',[Partial.Buffer,result.Buffer],['mode','frames','bins','population','blocks','finish'],
                   [aMode,aInput.Frames,aInput.Bins,Population,Blocks,1],1,Sets);
 Trim(Mark,[]);

end;

// Normalize tensor features along the layer's channel dimension.
function TPasLLMDemucsDeviceLayers.Norm(const aInput:TPasLLMDemucsDeviceTensor;const aName:string;const aLayer:boolean):TPasLLMDemucsDeviceTensor;
var Mark:TPasLLMInt32;
    Stats:TPasLLMDemucsDeviceTensor;
    Op:TPasLLMDemucsElement;
begin

 Mark:=fTemps.Count;
 Stats:=Moments(aInput,1+ord(aLayer));

 if aLayer then begin
  Op:=TPasLLMDemucsElement.LayerNorm;
 end else begin
  Op:=TPasLLMDemucsElement.GroupNorm;
 end;

 result:=Element(aInput,Op,Stats.Buffer,Vector(aName+'.weight',aInput.Channels),Vector(aName+'.bias',aInput.Channels));
 Trim(Mark,[result]);

end;

// Apply the residual block and merge its skip connection.
function TPasLLMDemucsDeviceLayers.Residual(const aInput:TPasLLMDemucsDeviceTensor;const aName:string):TPasLLMDemucsDeviceTensor;
var Mark,Layer:TPasLLMInt32;
    Prefix:string;
    Delta:TPasLLMDemucsDeviceTensor;
begin

 Mark:=fTemps.Count;
 result:=aInput;

 for Layer:=0 to 1 do begin
  Prefix:=(aName+'.dconv.layers.')+IntToStr(Layer);
  Delta:=Conv(result,Prefix+'.0',false,1,1 shl Layer);
  Delta:=Norm(Delta,Prefix+'.1',false);
  Delta:=Element(Delta,TPasLLMDemucsElement.GELU);
  Delta:=Linear(Delta,Prefix+'.3');
  Delta:=Norm(Delta,Prefix+'.4',false);
  Delta:=Element(Delta,TPasLLMDemucsElement.Gate);
  result:=Element(result,TPasLLMDemucsElement.AddScaled,Delta.Buffer,Vector(Prefix+'.6.scale',result.Channels));
  Trim(Mark,[result]);
 end;

end;

function TPasLLMDemucsDeviceLayers.Encoder(const aInput:TPasLLMDemucsDeviceTensor;const aName:string;const aFrequency:boolean):TPasLLMDemucsDeviceTensor;
var Mark:TPasLLMInt32;
begin
 Mark:=fTemps.Count;
 result:=Conv(aInput,aName+'.conv',aFrequency,4,1);
 result:=Element(result,TPasLLMDemucsElement.GELU);
 result:=Residual(result,aName);
 result:=Linear(result,aName+'.rewrite');
 result:=Element(result,TPasLLMDemucsElement.Gate);
 Trim(Mark,[result]);
end;

// Apply the decoder stage with its corresponding skip features.
function TPasLLMDemucsDeviceLayers.Decoder(const aInput,aSkip:TPasLLMDemucsDeviceTensor;const aName:string;const aFrequency,aLast:boolean;
                                           const aLength:TPasLLMInt32;out aPre:TPasLLMDemucsDeviceTensor):TPasLLMDemucsDeviceTensor;
var Mark:TPasLLMInt32;
begin

 Mark:=fTemps.Count;

 if (aInput.Channels<>aSkip.Channels) or (Plane(aInput)<>Plane(aSkip)) then begin
  raise EArgumentException.Create('Incompatible device decoder skip '+aName);
 end;

 aPre:=Element(aInput,TPasLLMDemucsElement.Add,aSkip.Buffer);
 aPre:=Conv(aPre,aName+'.rewrite',aFrequency,1,1);
 aPre:=Element(aPre,TPasLLMDemucsElement.Gate);
 aPre:=Residual(aPre,aName);
 Trim(Mark,[aPre]);
 result:=Expand(aPre,aName+'.conv_tr',aFrequency,aLength);

 if not aLast then begin
  result:=Element(result,TPasLLMDemucsElement.GELU);
 end;

 Trim(Mark,[aPre,result]);

end;

// Compute grouped attention over the visible key and value rows.
function TPasLLMDemucsDeviceLayers.Attend(const aInput,aMemory:TPasLLMDemucsDeviceTensor;const aName:string):TPasLLMDemucsDeviceTensor;
// Channel width used in the transformer computation.
const Width=64;
var Mark,Head,Queries,Keys:TPasLLMInt32;
    Query,Key,Value,Scores,Joined:TPasLLMDemucsDeviceTensor;
begin

 if (aInput.Channels<>512) or (aMemory.Channels<>512) then begin
  raise EArgumentException.Create('Expected eight HTDemucs attention heads');
 end;

 Mark:=fTemps.Count;
 Query:=Project(aInput,aName+'.in_proj_weight',aName+'.in_proj_bias',0);
 Key:=Project(aMemory,aName+'.in_proj_weight',aName+'.in_proj_bias',1);
 Value:=Project(aMemory,aName+'.in_proj_weight',aName+'.in_proj_bias',2);
 Queries:=Query.Frames;
 Keys:=Key.Frames;
 Scores:=NewTensor(1,Queries,Keys);
 Joined:=NewTensor(Query.Channels,1,Queries);

 for Head:=0 to 7 do begin
  Matrix(Query.Buffer,Key.Buffer,nil,Scores.Buffer,Queries,Keys,Width,(Head*Width)*Queries,1,Queries,
         (Head*Width)*Keys,Keys,1,0,Keys,0);
  fBackend.DispatchKernel('demucssoftmax',[Scores.Buffer],['keys'],[Keys],Queries);
  Matrix(Value.Buffer,Scores.Buffer,nil,Joined.Buffer,Width,Queries,Keys,(Head*Width)*Keys,Keys,1,
         0,1,Keys,(Head*Width)*Queries,Queries,0);
 end;

 // Project the concatenated attention heads back to the hidden width.
 result:=Linear(Joined,aName+'.out_proj');
 Trim(Mark,[result]);

end;

// Apply one transformer layer to the time or frequency branch.
function TPasLLMDemucsDeviceLayers.TransformLayer(const aInput,aMemory:TPasLLMDemucsDeviceTensor;const aName:string;
                                                  const aCross:boolean):TPasLLMDemucsDeviceTensor;
var Mark:TPasLLMInt32;
    Query,Memory,Delta:TPasLLMDemucsDeviceTensor;
    FFNorm:string;
begin

 Mark:=fTemps.Count;
 Query:=Norm(aInput,aName+'.norm1',true);

 if aCross then begin
  Memory:=Norm(aMemory,aName+'.norm2',true);
  Delta:=Attend(Query,Memory,aName+'.cross_attn');
  FFNorm:=aName+'.norm3';
 end else begin
  Delta:=Attend(Query,Query,aName+'.self_attn');
  FFNorm:=aName+'.norm2';
 end;

 result:=Element(aInput,TPasLLMDemucsElement.AddScaled,Delta.Buffer,Vector(aName+'.gamma_1.scale',aInput.Channels));
 Trim(Mark,[result]);
 Delta:=Norm(result,FFNorm,true);
 Delta:=Linear(Delta,aName+'.linear1');
 Delta:=Element(Delta,TPasLLMDemucsElement.GELU);
 Delta:=Linear(Delta,aName+'.linear2');
 result:=Element(result,TPasLLMDemucsElement.AddScaled,Delta.Buffer,Vector(aName+'.gamma_2.scale',aInput.Channels));
 result:=Norm(result,aName+'.norm_out',false);
 Trim(Mark,[result]);

end;

function TPasLLMDemucsDeviceLayers.Positions(const aInput:TPasLLMDemucsDeviceTensor;const aBins:TPasLLMInt32;
                                             const aSpectral:boolean):TPasLLMDemucsDeviceTensor;
begin
 if not assigned(fPositions[aSpectral].Data) then begin
  fPositions[aSpectral]:=HTDemucsTensor(aInput.Channels,1,aInput.Frames);
  HTDemucsAddPositions(fPositions[aSpectral],aBins,aSpectral);
 end;
 result:=Element(aInput,TPasLLMDemucsElement.Add,ConstantBuffer(fPositions[aSpectral].Data));
end;

// Transform between the audio samples and the spectral representation.
function TPasLLMDemucsDeviceLayers.Fourier(const aInput:TPasLLMDemucsDeviceTensor;const aSamples:TPasLLMInt32;
                                           const aInverse:boolean):TPasLLMDemucsDeviceTensor;
var Scratch:TPasLLMDemucsDeviceTensor;
    Tables:TPasLLMGPUBuffer;
    Mark,Frames,Channels,Count,Span:TPasLLMInt32;
begin

 Frames:=(aSamples+(HTDemucsHop-1)) div HTDemucsHop;

 if aInverse then begin
  Channels:=aInput.Channels div 2;
  result:=NewTensor(Channels,1,aSamples);
 end else begin
  Channels:=aInput.Channels;
  result:=NewTensor(Channels*2,HTDemucsBins,Frames);
 end;

 // Bind the window and twiddle tables for the Fourier transform.
 Tables:=ConstantBuffer(fFFTTables);
 Mark:=fTemps.Count;
 Scratch:=NewTensor(Channels,Frames,8192);
 fBackend.DispatchKernel('demucsfftload',[aInput.Buffer,Tables,Scratch.Buffer],['frames','samples','inverse'],
                   [Frames,aSamples,ord(aInverse)],16,Frames,Channels);
 Span:=1;

 while Span<4096 do begin
  fBackend.DispatchKernel('demucsfftstage',[Scratch.Buffer,Tables],['halfSpan','inverse','frames'],[Span,ord(aInverse),Frames],
                    8,Frames,Channels);
  Span:=Span*2;
 end;

 Count:=result.Channels*Plane(result);
 fBackend.DispatchKernel('demucsfftstore',[Scratch.Buffer,Tables,result.Buffer],['frames','samples','inverse','count'],
                   [Frames,aSamples,ord(aInverse),Count],Groups(Count));
 Trim(Mark,[]);

end;

// Execute the separation network on the device and capture the requested intermediate tensors.
function TPasLLMDemucsDeviceLayers.Run(const aAudio:TPasLLMFloatDynamicArray;const aPrefix:string;const aTrace:TPasLLMHTDemucsTrace;
                                       const aDetailed:boolean):TPasLLMFloatDynamicArray;
var Wave,Spectrum,WaveStats,SpecStats,Previous,Pre:TPasLLMDemucsDeviceTensor;
    Saved,SavedWave:array[0..3] of TPasLLMDemucsDeviceTensor;
    Lengths:array[0..3] of TPasLLMInt32;
    Layer,Samples,Frames,Bins:TPasLLMInt32;
    Prefix:string;
    Detailed:boolean;

 procedure KeepLive;
 begin
  Trim(0,[Wave,Spectrum,WaveStats,SpecStats,Saved[0],Saved[1],Saved[2],Saved[3],SavedWave[0],SavedWave[1],SavedWave[2],SavedWave[3]]);
 end;

 procedure Trace(const aName:string;const aTensor:TPasLLMDemucsDeviceTensor;const aShape:array of TPasLLMInt64);
 begin
  if Detailed then begin
   aTrace(aPrefix+aName,aShape,Download(aTensor));
  end;
 end;

 procedure TraceGrid(const aName:string;const aTensor:TPasLLMDemucsDeviceTensor);
 begin
  if aTensor.Bins=1 then begin
   Trace(aName,aTensor,[1,aTensor.Channels,aTensor.Frames]);
  end else begin
   Trace(aName,aTensor,[1,aTensor.Channels,aTensor.Bins,aTensor.Frames]);
  end;
 end;

 // Expose the features in token order to the trace callback.
 procedure TraceTokens(const aName:string;const aTensor:TPasLLMDemucsDeviceTensor);
 var Data,View:TPasLLMFloatDynamicArray;
     Channel,Frame:TPasLLMInt32;
 begin

  if Detailed then begin

   Data:=Download(aTensor);
   SetLength(View,length(Data));

   for Frame:=0 to aTensor.Frames-1 do begin
    for Channel:=0 to aTensor.Channels-1 do begin
     View[(Frame*aTensor.Channels)+Channel]:=Data[(Channel*aTensor.Frames)+Frame];
    end;
   end;

   aTrace(aPrefix+aName,[1,aTensor.Frames,aTensor.Channels],View);

  end;

 end;

 // Reorder complex features into the reference trace layout.
 procedure TraceComplex(const aName:string;const aTensor:TPasLLMDemucsDeviceTensor;const aShape:array of TPasLLMInt64);
 var Data,View:TPasLLMFloatDynamicArray;
     Channel,Index,Area,Base:TPasLLMInt32;
 begin

  if Detailed then begin

   Data:=Download(aTensor);
   SetLength(View,length(Data));
   Area:=Plane(aTensor);

   for Channel:=0 to (aTensor.Channels div 2)-1 do begin

    Base:=(Channel*2)*Area;

    for Index:=0 to Area-1 do begin
     View[Base+(2*Index)]:=Data[Base+Index];
     View[(Base+(2*Index))+1]:=Data[(Base+Area)+Index];
    end;

   end;

   aTrace(aPrefix+aName,aShape,View);

  end;

 end;

begin

 Detailed:=aDetailed and assigned(aTrace);
 Samples:=length(aAudio) div 2;
 FillChar(Saved,SizeOf(Saved),0);
 FillChar(SavedWave,SizeOf(SavedWave),0);

 if assigned(aTrace) then begin
  aTrace(aPrefix+'input',[1,2,Samples],aAudio);
 end;

 fContext.Lock.Acquire;

 try

  Wave:=NewTensor(2,1,Samples);
  fContext.WriteBuffer(Wave.Buffer,0,@aAudio[0],length(aAudio)*4);
  Spectrum:=Fourier(Wave,Samples,false);
  Frames:=Spectrum.Frames;
  TraceComplex('spec',Spectrum,[1,2,HTDemucsBins,Frames,2]);
  TraceGrid('magnitude',Spectrum);
  SpecStats:=Moments(Spectrum,0);
  WaveStats:=Moments(Wave,0);
  Spectrum:=Element(Spectrum,TPasLLMDemucsElement.Normalize,SpecStats.Buffer);
  Wave:=Element(Wave,TPasLLMDemucsElement.Normalize,WaveStats.Buffer);
  TraceGrid('encoder.0.input',Spectrum);
  TraceGrid('tencoder.0.input',Wave);
  KeepLive;

  // Retain each skip on the device until its decoder has consumed it.
  for Layer:=0 to 3 do begin

   Lengths[Layer]:=Wave.Frames;
   Wave:=Encoder(Wave,'tencoder.'+IntToStr(Layer),false);
   Spectrum:=Encoder(Spectrum,'encoder.'+IntToStr(Layer),true);
   TraceGrid('tencoder.'+IntToStr(Layer),Wave);
   TraceGrid('encoder.'+IntToStr(Layer),Spectrum);

   if Layer=0 then begin
    Spectrum:=Element(Spectrum,TPasLLMDemucsElement.Embed,Vector('freq_emb.embedding.weight',Spectrum.Bins*Spectrum.Channels));
    TraceGrid('encoder.1.input',Spectrum);
   end;

   Saved[Layer]:=Spectrum;
   SavedWave[Layer]:=Wave;
   KeepLive;

  end;

  // Convert the spectral grid to time-major tokens before applying positional embeddings.
  Spectrum:=Linear(Spectrum,'channel_upsampler');
  Wave:=Linear(Wave,'channel_upsampler_t');
  Bins:=Spectrum.Bins;

  Trace('channel_upsampler',Spectrum,[1,Spectrum.Channels,Plane(Spectrum)]);
  TraceGrid('channel_upsampler_t',Wave);
  TraceGrid('crosstransformer.input.x',Spectrum);
  TraceGrid('crosstransformer.input.xt',Wave);
  Spectrum:=Element(Spectrum,TPasLLMDemucsElement.Tokens);
  Spectrum.Bins:=1;
  Spectrum.Frames:=Frames*Bins;
  Spectrum:=Norm(Spectrum,'crosstransformer.norm_in',true);
  Wave:=Norm(Wave,'crosstransformer.norm_in_t',true);
  TraceTokens('crosstransformer.norm_in',Spectrum);
  TraceTokens('crosstransformer.norm_in_t',Wave);
  Spectrum:=Positions(Spectrum,Bins,true);
  Wave:=Positions(Wave,1,false);
  TraceTokens('crosstransformer.layers.0.input',Spectrum);
  TraceTokens('crosstransformer.layers_t.0.input',Wave);
  KeepLive;

  for Layer:=0 to 4 do begin
   Previous:=Spectrum;
   Prefix:='crosstransformer.layers.'+IntToStr(Layer);
   Spectrum:=TransformLayer(Previous,Wave,Prefix,odd(Layer));
   TraceTokens(Prefix,Spectrum);
   Prefix:='crosstransformer.layers_t.'+IntToStr(Layer);
   Wave:=TransformLayer(Wave,Previous,Prefix,odd(Layer));
   TraceTokens(Prefix,Wave);
   KeepLive;
  end;

  Spectrum.Bins:=Bins;
  Spectrum.Frames:=Frames;
  Spectrum:=Element(Spectrum,TPasLLMDemucsElement.Grid);
  TraceGrid('crosstransformer.output.x',Spectrum);
  TraceGrid('crosstransformer.output.xt',Wave);
  Spectrum:=Linear(Spectrum,'channel_downsampler');
  Wave:=Linear(Wave,'channel_downsampler_t');

  Trace('channel_downsampler',Spectrum,[1,Spectrum.Channels,Plane(Spectrum)]);
  TraceGrid('channel_downsampler_t',Wave);
  KeepLive;

  // Synthesize the predicted complex planes, then combine both waveform predictions.
  for Layer:=0 to 3 do begin
   Prefix:='decoder.'+IntToStr(Layer);
   Spectrum:=Decoder(Spectrum,Saved[3-Layer],Prefix,true,Layer=3,Frames,Pre);
   TraceGrid(Prefix+'.pre',Pre);
   TraceGrid(Prefix,Spectrum);
   Prefix:='tdecoder.'+IntToStr(Layer);
   Wave:=Decoder(Wave,SavedWave[3-Layer],Prefix,false,Layer=3,Lengths[3-Layer],Pre);
   TraceGrid(Prefix,Wave);
   Saved[3-Layer].Buffer:=nil;
   SavedWave[3-Layer].Buffer:=nil;
   KeepLive;
  end;

  if ((((Spectrum.Channels<>16) or (Spectrum.Bins<>HTDemucsBins)) or (Spectrum.Frames<>Frames)) or
     (Wave.Channels<>8)) or (Wave.Frames<>Samples) then begin
   raise EArgumentException.Create('Expected four stereo device predictions');
  end;

  Spectrum:=Element(Spectrum,TPasLLMDemucsElement.Denormalize,SpecStats.Buffer);

  Trace('mask.input',Spectrum,[1,4,4,HTDemucsBins,Frames]);
  TraceComplex('mask.output',Spectrum,[1,4,2,HTDemucsBins,Frames,2]);
  Spectrum:=Fourier(Spectrum,Samples,true);

  Trace('ispec',Spectrum,[1,4,2,Samples]);
  Wave:=Element(Wave,TPasLLMDemucsElement.Denormalize,WaveStats.Buffer);
  Wave:=Element(Wave,TPasLLMDemucsElement.Add,Spectrum.Buffer);
  result:=Download(Wave);

 finally
  Trim(0,[]);
  fContext.Lock.Release;
 end;

 if assigned(aTrace) then begin
  aTrace(aPrefix+'output',[1,4,2,Samples],result);
 end;

end;

type TPasLLMDemucsShape=array of TPasLLMInt64;
     TPasLLMDemucsReference=record
      Name:string;
      Shape:TPasLLMDemucsShape;
      Data:TPasLLMFloatDynamicArray;
     end;
     TPasLLMDemucsReferences=array of TPasLLMDemucsReference;

     // Compares intermediate separation tensors from the device and CPU.
     { TPasLLMDemucsComparison }
     TPasLLMDemucsComparison=class
      private
       fEntries:TPasLLMDemucsReferences;
       fCount:TPasLLMInt32;
       fIndex:TPasLLMInt32;
       fPrefix:string;
       fTrace:TPasLLMHTDemucsTrace;
       fDetailed:boolean;
      public
       constructor Create(const aPrefix:string;const aTrace:TPasLLMHTDemucsTrace;const aDetailed:boolean);
       destructor Destroy; override;
       procedure Capture(const aName:string;const aShape:array of TPasLLMInt64;const aData:TPasLLMFloatDynamicArray);
       procedure Compare(const aName:string;const aShape:array of TPasLLMInt64;const aData:TPasLLMFloatDynamicArray);
       procedure Finish;
     end;

{ TPasLLMDemucsComparison }

constructor TPasLLMDemucsComparison.Create(const aPrefix:string;const aTrace:TPasLLMHTDemucsTrace;const aDetailed:boolean);
begin
 inherited Create;
 fPrefix:=aPrefix;
 fTrace:=aTrace;
 fDetailed:=aDetailed;
end;

destructor TPasLLMDemucsComparison.Destroy;
begin
 fEntries:=nil;
 inherited Destroy;
end;

// Write the traced tensor using the reference shape and data type.
procedure TPasLLMDemucsComparison.Capture(const aName:string;const aShape:array of TPasLLMInt64;const aData:TPasLLMFloatDynamicArray);
var Index:TPasLLMInt32;
begin

 if length(fEntries)<=fCount then begin
  SetLength(fEntries,(fCount*2)+16);
 end;

 fEntries[fCount].Name:=aName;
 SetLength(fEntries[fCount].Shape,length(aShape));

 for Index:=0 to length(aShape)-1 do begin
  fEntries[fCount].Shape[Index]:=aShape[Index];
 end;

 fEntries[fCount].Data:=copy(aData);
 inc(fCount);

end;

// Compare the computed values with the reference and report deviations.
procedure TPasLLMDemucsComparison.Compare(const aName:string;const aShape:array of TPasLLMInt64;const aData:TPasLLMFloatDynamicArray);
// Relative tolerance for comparing device and reference activations.
const RelativeLimit:TPasLLMDouble=1e-4;
var Index:TPasLLMSizeInt;
    Peak,MaxError,Energy,ErrorEnergy,Expected,Delta:TPasLLMDouble;
begin

 if (((fIndex>=fCount) or (fEntries[fIndex].Name<>aName)) or (length(fEntries[fIndex].Data)<>length(aData))) or
    (length(fEntries[fIndex].Shape)<>length(aShape)) then begin
  raise EPasLLMBackendGPU.Create('Unexpected GPU layer '+aName);
 end;

 // Compare the extents before comparing the layer values.
 for Index:=0 to length(aShape)-1 do begin
  if fEntries[fIndex].Shape[Index]<>aShape[Index] then begin
   raise EPasLLMBackendGPU.Create('GPU layer shape differs at '+aName);
  end;
 end;

 // Accumulate the reference energy and the largest absolute difference.
 Peak:=0.0;
 MaxError:=0.0;
 Energy:=0.0;
 ErrorEnergy:=0.0;

 for Index:=0 to length(aData)-1 do begin

  Expected:=fEntries[fIndex].Data[Index];
  Delta:=aData[Index]-Expected;

  if IsNan(Delta) or IsInfinite(Delta) then begin
   raise EPasLLMBackendGPU.Create('Nonfinite GPU comparison at '+aName);
  end;

  Peak:=max(Peak,abs(Expected));
  MaxError:=max(MaxError,abs(Delta));
  Energy:=Energy+sqr(Expected);
  ErrorEnergy:=ErrorEnergy+sqr(Delta);

 end;

 if (MaxError>((1.0+Peak)*RelativeLimit)) or (ErrorEnergy>(sqr(RelativeLimit)*max(Energy,1e-12))) then begin
  raise EPasLLMBackendGPU.CreateFmt('GPU layer %s differs: max abs %.8g, peak %.8g, relative RMS %.8g',
                                    [aName,MaxError,Peak,sqrt(ErrorEnergy/max(Energy,1e-12))]);
 end;

 fEntries[fIndex].Data:=nil;
 inc(fIndex);

 if assigned(fTrace) and ((fDetailed or (aName=(fPrefix+'input'))) or (aName=(fPrefix+'output'))) then begin
  fTrace(aName,aShape,aData);
 end;

end;

procedure TPasLLMDemucsComparison.Finish;
begin
 if fIndex<>fCount then begin
  raise EPasLLMBackendGPU.Create('Missing GPU layer '+fEntries[fIndex].Name);
 end;
end;

{ TPasLLMHTDemucsGPU }

constructor TPasLLMHTDemucsGPU.Create(const aDirectory:string;const aBackend:TPasLLMBackendGPU;const aCompare:boolean;
                                      const aDeviceMembers:TPasLLMInt32);
begin
 inherited Create(aDirectory);
 if not assigned(aBackend) then begin
  raise EArgumentException.Create('HTDemucs requires a GPU backend');
 end;
 fBackend:=aBackend;
 fCompare:=aCompare;
 fDeviceMembers:=aDeviceMembers;
end;

destructor TPasLLMHTDemucsGPU.Destroy;
begin
 inherited Destroy;
end;

// Select the weight owner once per bag member, before processing any of its segments.
function TPasLLMHTDemucsGPU.CreateLayers(const aFileName:string;const aMember:TPasLLMInt32):TPasLLMDemucsLayers;
begin
 if TPasLLMOffload.UsesDevice(aMember,HTDemucsStemCount,fDeviceMembers) then begin
  result:=TPasLLMDemucsDeviceLayers.Create(aFileName,fBackend);
 end else begin
  result:=inherited CreateLayers(aFileName,aMember);
 end;
end;

// Separate a single overlapping window of the input audio.
function TPasLLMHTDemucsGPU.Segment(const aLayers:TPasLLMDemucsLayers;const aAudio:TPasLLMFloatDynamicArray;const aPrefix:string;
                                    const aTrace:TPasLLMHTDemucsTrace;const aDetailed:boolean):TPasLLMFloatDynamicArray;
var Comparison:TPasLLMDemucsComparison;
begin

 // Host members use the same segmentation and trace contract as the CPU separator.
 if not (aLayers is TPasLLMDemucsDeviceLayers) then begin
  result:=inherited Segment(aLayers,aAudio,aPrefix,aTrace,aDetailed);
  exit;
 end;

 // Validate each device layer against the corresponding CPU result when requested.
 if fCompare then begin

  Comparison:=TPasLLMDemucsComparison.Create(aPrefix,aTrace,aDetailed);

  try
   inherited Segment(aLayers,aAudio,aPrefix,Comparison.Capture,true);
   result:=TPasLLMDemucsDeviceLayers(aLayers).Run(aAudio,aPrefix,Comparison.Compare,true);
   Comparison.Finish;
  finally
   FreeAndNil(Comparison);
  end;

 end else begin
  result:=TPasLLMDemucsDeviceLayers(aLayers).Run(aAudio,aPrefix,aTrace,aDetailed);
 end;

end;

end.
