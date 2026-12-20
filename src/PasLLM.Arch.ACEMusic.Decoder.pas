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
unit PasLLM.Arch.ACEMusic.Decoder;
{$i PasLLM.inc}

// The spectral decoder expands latent frames into stereo spectra and reconstructs overlapping PCM tiles.
interface

uses Classes,SysUtils,PasMP,PasLLM.Types,PasLLM.SafeTensors,PasLLM.Backend.GPU;

// A plane owns host samples or refers to a device buffer with the same layout.
type TPasLLMFlashPlane=record
      Data:TPasLLMFloatDynamicArray;
      Buffer:TPasLLMGPUBuffer;
      Frames:TPasLLMInt32;
      Bins:TPasLLMInt32;
      Channels:TPasLLMInt32;
     end;

     // Constants and reusable activation planes remain on the device between tiles.
     { TPasLLMFlashDecoder }
     TPasLLMFlashDecoder=class
      private
       fWeights:TPasLLMSafeTensorsCheckpoint;
       fBackend:TPasLLMBackendGPU;
       fContext:TPasLLMGPUContext;
       fPool:TPasMP;
       fBuffers:TList;
       fAvailable:TList;
       fTables:TPasLLMGPUBuffer;
       fPCM:TPasLLMGPUBuffer;
       fConstants:TStringList;
       // The periodic Hann window and the positive FFT roots share one buffer.
       procedure PrepareTransform;
       // Inverse FFT and overlap-add write the retained region of a single channel.
       procedure Synthesize(const aPlane:TPasLLMFlashPlane;const aFirst,aCount,aOffset:TPasLLMInt32);
       function Plane(const aFrames,aBins,aChannels:TPasLLMInt32):TPasLLMFlashPlane;
       procedure Drop(var aValue:TPasLLMFlashPlane);
       procedure ReleaseBuffers;
       function Weight(const aName:string;const aShape:array of TPasLLMInt32):TPasLLMFlashPlane;
       procedure Rows(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;
                      const aFromIndex,aToIndex:TPasMPNativeInt);
       function Conv(const aInput:TPasLLMFlashPlane;const aName:string;const aOut,aHeight,aWidth:TPasLLMInt32;
                     const aSkip:TPasLLMFlashPlane;const aTime:TPasLLMInt32=1;const aFreq:TPasLLMInt32=1;
                     const aTranspose:boolean=false):TPasLLMFlashPlane;
       function Map(const aInput:TPasLLMFlashPlane;const aName:string;const aMode:TPasLLMInt32=0;
                    const aSide:TPasLLMInt32=0):TPasLLMFlashPlane;
       procedure Block(var aValue:TPasLLMFlashPlane;const aName:string;const aOut,aTime,aFreq:TPasLLMInt32);
       function DecodeTile(const aLatents:TPasLLMFloatDynamicArray;const aDevice:TPasLLMGPUBuffer;
                           const aStart,aFrames,aDone,aLimit:TPasLLMInt32):TPasLLMFloatDynamicArray;
      public
       constructor Create(const aDirectory:string;const aPool:TPasMP;const aBackend:TPasLLMBackendGPU);
       destructor Destroy; override;
       // The optional device view belongs to the preceding solver and has the same extent as aLatents.
       function Decode(const aLatents:TPasLLMFloatDynamicArray;
                       const aDevice:TPasLLMGPUBuffer=nil):TPasLLMFloatDynamicArray;
     end;

implementation

uses Math,PasLLM.Arch.HTDemucs.Matrix,PasLLM.Arch.HTDemucs.Spectrum;

// The row worker reads the source, folded kernel and optional skip connection from one job.
type TPasLLMFlashConv=record
      Input:TPasLLMFlashPlane;
      Weight:TPasLLMFlashPlane;
      Bias:TPasLLMFlashPlane;
      Skip:TPasLLMFlashPlane;
      Output:TPasLLMFlashPlane;
      Height:TPasLLMInt32;
      Width:TPasLLMInt32;
      Time:TPasLLMInt32;
      Freq:TPasLLMInt32;
      Transpose:boolean;
     end;
     PPasLLMFlashConv=^TPasLLMFlashConv;

// The panel size bounds the temporary storage of each worker.
const TileRows=32;

{ TPasLLMFlashDecoder }

// The checkpoint and optional device resources live for the duration of a song.
constructor TPasLLMFlashDecoder.Create(const aDirectory:string;const aPool:TPasMP;const aBackend:TPasLLMBackendGPU);
begin
 inherited Create;
 fPool:=aPool;
 fBackend:=aBackend;
 fBuffers:=TList.Create;
 fAvailable:=TList.Create;
 fConstants:=TStringList.Create;
 fConstants.OwnsObjects:=true;
 fWeights:=TPasLLMSafeTensorsCheckpoint.Create(IncludeTrailingPathDelimiter(aDirectory)+'weights.safetensors');
 if assigned(fBackend) then begin
  fContext:=fBackend.GPUContext;
  PrepareTransform;
 end;
end;

// The buffers depend on the device context and are released first.
destructor TPasLLMFlashDecoder.Destroy;
begin
 if assigned(fBuffers) then begin
  ReleaseBuffers;
 end;
 FreeAndNil(fPCM);
 FreeAndNil(fTables);
 FreeAndNil(fAvailable);
 FreeAndNil(fBuffers);
 FreeAndNil(fConstants);
 FreeAndNil(fWeights);
 inherited Destroy;
end;

// The same table layout supplies all twelve radix-two stages and the synthesis window.
procedure TPasLLMFlashDecoder.PrepareTransform;
const TwoPi:TPasLLMDouble=6.2831853071795864769;
var Values:TPasLLMFloatDynamicArray;
    Index:TPasLLMInt32;
    Phase:TPasLLMFloat;
begin
 SetLength(Values,8192);
 for Index:=0 to 4095 do begin
  Phase:=Index*TPasLLMFloat(TwoPi/4096);
  Values[Index]:=0.5-(0.5*TPasLLMFloat(cos(Phase)));
 end;
 for Index:=0 to 2047 do begin
  Values[4096+Index]:=cos((TwoPi*Index)/4096);
  Values[6144+Index]:=sin((TwoPi*Index)/4096);
 end;
 fContext.Lock.Acquire;
 try
  fTables:=fContext.AllocateBuffer(8192*4,TPasLLMGPUBufferUsage.DeviceLocal);
  fContext.WriteBuffer(fTables,0,pointer(Values),8192*4);
 finally
  fContext.Lock.Release;
 end;
end;

// Each channel writes only the committed samples from the current tile.
procedure TPasLLMFlashDecoder.Synthesize(const aPlane:TPasLLMFlashPlane;
                                        const aFirst,aCount,aOffset:TPasLLMInt32);
var Scratch:TPasLLMFlashPlane;
    Span:TPasLLMInt32;
    Stage:TPasLLMGPUKernel;
begin
 Scratch:=Plane(aPlane.Frames,4096,2);
 fBackend.RecordKernel(fContext.GetKernel('flashfft',[],[]),[aPlane.Buffer,Scratch.Buffer],[],[],16,aPlane.Frames);
 Stage:=fContext.GetKernel('demucsfftstage',[],[]);
 Span:=1;
 while Span<4096 do begin
  fBackend.RecordKernel(Stage,[Scratch.Buffer,fTables],['halfSpan','inverse','frames'],
                        [Span,1,aPlane.Frames],8,aPlane.Frames);
  Span:=Span*2;
 end;
 fBackend.RecordKernel(fContext.GetKernel('flashola',[],[]),[Scratch.Buffer,fTables,fPCM],
                       ['frames','first','count','offset'],[aPlane.Frames,aFirst,aCount,aOffset],
                       (aCount+255) div 256);
 Drop(Scratch);
end;

// Best-fit reuse is safe after the last recorded use of a plane because kernels have memory barriers.
function TPasLLMFlashDecoder.Plane(const aFrames,aBins,aChannels:TPasLLMInt32):TPasLLMFlashPlane;
var Count:TPasLLMSizeInt;
    Index,Best:TPasLLMInt32;
    Candidate:TPasLLMGPUBuffer;
begin
 result.Data:=nil;
 result.Buffer:=nil;
 result.Frames:=aFrames;
 result.Bins:=aBins;
 result.Channels:=aChannels;
 Count:=(aFrames*aBins)*aChannels;
 if assigned(fContext) then begin

  // A buffer referenced by an earlier command must survive until the batch finishes.
  Best:=-1;
  for Index:=0 to fAvailable.Count-1 do begin
   Candidate:=TPasLLMGPUBuffer(fAvailable[Index]);
   if (Candidate.Size>=TPasLLMSizeUInt(Count*4)) and
      ((Best<0) or (Candidate.Size<result.Buffer.Size)) then begin
    result.Buffer:=Candidate;
    Best:=Index;
   end;
  end;
  if Best>=0 then begin
   fAvailable.Delete(Best);
  end else begin
   result.Buffer:=fContext.AllocateBuffer(Count*4,TPasLLMGPUBufferUsage.DeviceLocal);
   fBuffers.Add(result.Buffer);
  end;

 end else begin
  SetLength(result.Data,Count);
 end;
end;

// A consumed plane relinquishes its transient device allocation.
procedure TPasLLMFlashDecoder.Drop(var aValue:TPasLLMFlashPlane);
begin
 if assigned(aValue.Buffer) then begin
  fAvailable.Add(aValue.Buffer);
  aValue.Buffer:=nil;
 end;
 aValue.Data:=nil;
 aValue.Frames:=0;
 aValue.Bins:=0;
 aValue.Channels:=0;
end;

// Any remaining allocations belong to an unfinished tile.
procedure TPasLLMFlashDecoder.ReleaseBuffers;
var Buffer:TPasLLMGPUBuffer;
begin
 while fBuffers.Count>0 do begin
  Buffer:=TPasLLMGPUBuffer(fBuffers.Last);
  fBuffers.Delete(fBuffers.Count-1);
  FreeAndNil(Buffer);
 end;
end;

// The portable decoder stores folded kernels in output, time, frequency, input order.
function TPasLLMFlashDecoder.Weight(const aName:string;const aShape:array of TPasLLMInt32):TPasLLMFlashPlane;
var Tensor:TPasLLMSafeTensorsTensor;
    Data:pointer;
    Index:TPasLLMInt32;
begin

 // The checkpoint stores the shape of the already folded convolution.
 result.Data:=nil;
 result.Buffer:=nil;
 result.Frames:=0;
 result.Bins:=0;
 result.Channels:=0;
 Tensor:=fWeights.Find(aName);
 if (not assigned(Tensor)) or (Tensor.DataType<>TPasLLMSafeTensorsDataType.F32) or
    (length(Tensor.Shape)<>length(aShape)) then begin
  raise EArgumentException.Create('Invalid Flash decoder weight '+aName);
 end;
 for Index:=0 to length(aShape)-1 do begin
  if Tensor.Shape[Index]<>aShape[Index] then begin
   raise EArgumentException.Create('Invalid Flash decoder dimensions for '+aName);
  end;
 end;

 // Device constants are shared by all tiles of a song.
 if assigned(fContext) then begin
  Index:=fConstants.IndexOf(aName);
  if Index<0 then begin
   result.Buffer:=fContext.AllocateBuffer(Tensor.DataSize,TPasLLMGPUBufferUsage.DeviceLocal);
   try
    Data:=Tensor.MappedData;
    if not assigned(Data) then begin
     result.Data:=Tensor.ReadAsFloats;
     Data:=pointer(result.Data);
    end;
    fContext.WriteBuffer(result.Buffer,0,Data,Tensor.DataSize);
    fConstants.AddObject(aName,result.Buffer);
    result.Data:=nil;
   except
    FreeAndNil(result.Buffer);
    raise;
   end;
  end else begin
   result.Buffer:=TPasLLMGPUBuffer(fConstants.Objects[Index]);
  end;
 end else begin
  result.Data:=Tensor.ReadAsFloats;
 end;

end;

// Gather bounded tiles of the input in the same order as the folded kernel.
procedure TPasLLMFlashDecoder.Rows(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;
                                  const aFromIndex,aToIndex:TPasMPNativeInt);
var Job:PPasLLMFlashConv;
    Tile,First,Count,Row,Column,Frame,Bin:TPasLLMInt32;
    KernelRow,KernelColumn,SrcY,SrcX:TPasLLMInt32;
    Base,Offset,Depth,Inputs,Outputs,Skip:TPasLLMInt32;
    Panel:TPasLLMFloatDynamicArray;
    Value:TPasLLMFloat;
begin

 // Each worker reuses one bounded panel for all its output rows.
 Job:=aData;
 Inputs:=Job^.Input.Channels;
 Outputs:=Job^.Output.Channels;
 Depth:=(Job^.Height*Job^.Width)*Inputs;
 SetLength(Panel,TileRows*Depth);

 for Tile:=aFromIndex to aToIndex do begin

  // The last tile may cover fewer rows than the panel can hold.
  First:=Tile*TileRows;
  Count:=min(TileRows,(Job^.Output.Frames*Job^.Output.Bins)-First);
  FillChar(Panel[0],Count*Depth*4,0);

  // Each output coordinate selects the contributing source samples.
  for Row:=0 to Count-1 do begin
   Frame:=(First+Row) div Job^.Output.Bins;
   Bin:=(First+Row) mod Job^.Output.Bins;
   for KernelRow:=0 to Job^.Height-1 do begin
    if Job^.Transpose then begin
     SrcY:=(Frame+((Job^.Height-Job^.Time) div 2))-KernelRow;
     if (SrcY mod Job^.Time)<>0 then begin
      continue;
     end;
     SrcY:=SrcY div Job^.Time;
    end else begin
     SrcY:=(Frame+KernelRow)-(Job^.Height div 2);
    end;
    if (SrcY<0) or (SrcY>=Job^.Input.Frames) then begin
     continue;
    end;
    for KernelColumn:=0 to Job^.Width-1 do begin
     if Job^.Transpose then begin
      SrcX:=(Bin+((Job^.Width-Job^.Freq) div 2))-KernelColumn;
      if (SrcX mod Job^.Freq)<>0 then begin
       continue;
      end;
      SrcX:=SrcX div Job^.Freq;
     end else begin
      SrcX:=(Bin+KernelColumn)-(Job^.Width div 2);
     end;
     if (SrcX>=0) and (SrcX<Job^.Input.Bins) then begin
      Base:=((SrcY*Job^.Input.Bins)+SrcX)*Inputs;
     Offset:=(Row*Depth)+(((KernelRow*Job^.Width)+KernelColumn)*Inputs);
      Move(Job^.Input.Data[Base],Panel[Offset],Inputs*4);
     end;
    end;
   end;
  end;

  // The bias and nearest-neighbor projection apply at the expanded resolution.
  HTDemucsMultiply(Count,Outputs,Depth,@Panel[0],Depth,@Job^.Weight.Data[0],Depth,
                   @Job^.Output.Data[First*Outputs],Outputs,false,true);
  for Row:=First to (First+Count)-1 do begin
   Frame:=(Row div Job^.Output.Bins) div Job^.Time;
   Bin:=(Row mod Job^.Output.Bins) div Job^.Freq;
   Skip:=((Frame*Job^.Input.Bins)+Bin)*Outputs;
   for Column:=0 to Outputs-1 do begin
    Offset:=(Row*Outputs)+Column;
    Value:=Job^.Output.Data[Offset]+Job^.Bias.Data[Column];
    if assigned(Job^.Skip.Data) then begin
     Value:=Value+Job^.Skip.Data[Skip+Column];
    end;
    Job^.Output.Data[Offset]:=Value;
   end;
  end;

 end;

end;

// A convolution can enlarge either axis and add a residual projection.
function TPasLLMFlashDecoder.Conv(const aInput:TPasLLMFlashPlane;const aName:string;
                                  const aOut,aHeight,aWidth:TPasLLMInt32;
                                  const aSkip:TPasLLMFlashPlane;const aTime,aFreq:TPasLLMInt32;
                                  const aTranspose:boolean):TPasLLMFlashPlane;
var Job:TPasLLMFlashConv;
    Groups,BlockSize:TPasLLMInt32;
    Skip:TPasLLMGPUBuffer;
    Kernel:TPasLLMUTF8String;
begin

 Job.Input:=aInput;
 Job.Skip:=aSkip;
 Job.Height:=aHeight;
 Job.Width:=aWidth;
 Job.Time:=aTime;
 Job.Freq:=aFreq;
 Job.Transpose:=aTranspose;

 // Pointwise kernels preserve both input axes.
 if (aHeight=1) and (aWidth=1) then begin
  Job.Weight:=Weight(aName+'.weight',[aOut,aInput.Channels]);
 end else begin
  Job.Weight:=Weight(aName+'.weight',[aOut,aHeight,aWidth,aInput.Channels]);
 end;
 Job.Bias:=Weight(aName+'.bias',[aOut]);
 result:=Plane(aInput.Frames*aTime,aInput.Bins*aFreq,aOut);
 Job.Output:=result;

 // The CPU and device kernels consume the same folded weights.
 if assigned(fContext) and (aOut=2) then begin
  Groups:=aInput.Frames*aInput.Bins;
  fBackend.RecordKernel(fContext.GetKernel('flashstereo',[],[]),
                        [aInput.Buffer,Job.Weight.Buffer,Job.Bias.Buffer,result.Buffer],
                        ['frames','bins'],[aInput.Frames,aInput.Bins],min(Groups,32768),(Groups+32767) div 32768);
 end else if assigned(fContext) then begin
  Skip:=aSkip.Buffer;
  if not assigned(Skip) then begin
   Skip:=aInput.Buffer;
  end;

  // Large output tiles amortize input and weight loads across four rows and four channels per lane.
  if ((aInput.Frames*aInput.Bins)>=32) and ((aOut mod 64)=0) then begin
   BlockSize:=64;
   Kernel:='flashconv';
  end else begin
   BlockSize:=16;
   Kernel:='musicconv';
  end;
  Groups:=(((aInput.Frames*aInput.Bins)+BlockSize)-1) div BlockSize;
  fBackend.RecordKernel(fContext.GetKernel(Kernel,[],[]),
                        [aInput.Buffer,Job.Weight.Buffer,Job.Bias.Buffer,Skip,result.Buffer],
                        ['frames','bins','inputs','outputs','height','width',
                         'timeStride','binStride','transposeMode','skipMode'],
                        [aInput.Frames,aInput.Bins,aInput.Channels,aOut,aHeight,aWidth,aTime,aFreq,
                         ord(aTranspose),ord(assigned(aSkip.Buffer))],
                        ((aOut+BlockSize)-1) div BlockSize,min(Groups,32768),(((Groups+32767) div 32768)*aTime)*aFreq);
 end else begin
  Groups:=(((result.Frames*result.Bins)+TileRows)-1) div TileRows;
  if assigned(fPool) and (Groups>1) then begin
   fPool.Invoke(fPool.ParallelFor(@Job,0,Groups-1,Rows,1,PasMPDefaultDepth,nil,0,0,0,false));
  end else begin
   Rows(nil,0,@Job,0,Groups-1);
  end;
 end;

end;

// Apply SnakeBeta or move the bottleneck and stereo axes into contiguous channel rows.
function TPasLLMFlashDecoder.Map(const aInput:TPasLLMFlashPlane;const aName:string;
                                 const aMode,aSide:TPasLLMInt32):TPasLLMFlashPlane;
var Alpha,Beta:TPasLLMFlashPlane;
    Count,Groups,Index,Row,Channel,Factor,Factors,Offset:TPasLLMInt32;
    Value:TPasLLMFloat;
begin

 // The map mode selects the layout of the destination plane.
 case aMode of
  1:begin
   result:=Plane(aInput.Frames,8,1024);
  end;
  2:begin
   result:=Plane(aInput.Frames,8,1024);
  end;
  else begin
   result:=Plane(aInput.Frames,aInput.Bins,aInput.Channels);
  end;
 end;

 // Only the activation mode needs the learned per-channel factors.
 Offset:=aSide*result.Channels;
 Count:=(result.Frames*result.Bins)*result.Channels;
 if aMode=0 then begin
  if result.Bins=1 then begin
   Factors:=result.Channels;
  end else begin
   Factors:=result.Bins;
  end;
  Alpha:=Weight(aName+'.alpha',[Factors]);
  Beta:=Weight(aName+'.inverse_beta',[Factors]);
 end else begin
  Alpha.Buffer:=aInput.Buffer;
  Beta.Buffer:=aInput.Buffer;
 end;

 // Each invocation writes one component of the transformed plane.
 if assigned(fContext) then begin
  Groups:=(Count+255) div 256;
  fBackend.RecordKernel(fContext.GetKernel('musicsnake',[],[]),[aInput.Buffer,Alpha.Buffer,Beta.Buffer,result.Buffer],
                          ['count','channels','bins','split','offset'],[Count,result.Channels,result.Bins,aMode,Offset],
                          min(Groups,32768),(Groups+32767) div 32768);
 end else begin
  for Index:=0 to Count-1 do begin
   Row:=Index div result.Channels;
   Channel:=Index mod result.Channels;
   case aMode of
    1:begin
     result.Data[Index]:=aInput.Data[(((Row div 8)*8192)+(Channel*8))+(Row mod 8)];
    end;
    2:begin
     result.Data[Index]:=aInput.Data[((Row*2048)+Channel)+Offset];
    end;
    else begin
     if result.Bins=1 then begin
      Factor:=Channel;
     end else begin
      Factor:=Row mod result.Bins;
     end;
     Value:=aInput.Data[Index];
     result.Data[Index]:=Value+(sqr(sin(Value*Alpha.Data[Factor]))*Beta.Data[Factor]);
    end;
   end;
  end;
 end;

end;

// The residual path projects the input to the channel count of the second convolution.
procedure TPasLLMFlashDecoder.Block(var aValue:TPasLLMFlashPlane;const aName:string;
                                    const aOut,aTime,aFreq:TPasLLMInt32);
var Empty,Skip,First,Second:TPasLLMFlashPlane;
begin
 FillChar(Empty,SizeOf(TPasLLMFlashPlane),#0);
 Skip:=Conv(aValue,aName+'projection',aOut,1,1,Empty);
 First:=Map(aValue,aName+'act');
 Drop(aValue);
 Second:=Conv(First,aName+'conv1',aOut,3,3,Empty);
 Drop(First);
 First:=Map(Second,aName+'act');
 Drop(Second);
 aValue:=Conv(First,aName+'transposed_conv',aOut,max(3,2*aTime),max(3,2*aFreq),Skip,aTime,aFreq,true);
 Drop(First);
 Drop(Skip);
end;

// A tile produces two planar channels with 1920 samples per latent frame.
function TPasLLMFlashDecoder.DecodeTile(const aLatents:TPasLLMFloatDynamicArray;const aDevice:TPasLLMGPUBuffer;
                                       const aStart,aFrames,aDone,aLimit:TPasLLMInt32):TPasLLMFloatDynamicArray;
// Both stereo streams use the same seven decoder stages.
const Stages=7;
// Each stage has one channel count and one frequency stride.
type TStageValues=array[0..Stages-1] of TPasLLMInt32;
// Channel counts and frequency strides follow the seven decoder stages.
const Widths:TStageValues=(
       1024,
       512,
       512,
       512,
       256,
       256,
       128
      );
      Freq:TStageValues=(
       2,
       2,
       2,
       2,
       4,
       2,
       2
      );
var Empty,Value,Other,Skip,Pair:TPasLLMFlashPlane;
    Frames,Side,Index:TPasLLMInt32;
    Wave:TPasLLMFloatDynamicArray;
    Submit:boolean;
begin

 // The output covers both channels before the next tile is blended.
 Frames:=aFrames;
 result:=nil;
 FillChar(Empty,SizeOf(TPasLLMFlashPlane),#0);
 Submit:=false;
 if assigned(fContext) then begin
  fBackend.BeginKernelBatch;
 end else begin
  SetLength(result,(2*Frames)*1920);
 end;
 try

  // Expand each latent into eight frequency bins before separating the stereo branches.
  Value:=Plane(Frames,1,128);
  if assigned(fContext) then begin
   if assigned(aDevice) then begin
    fBackend.RecordCopy(aDevice,Value.Buffer,aStart*512,0,Frames*512);
   end else begin
    fContext.WriteBuffer(Value.Buffer,0,@aLatents[aStart*128],Frames*512);
   end;
  end else begin
   Value.Data:=copy(aLatents,aStart*128,Frames*128);
  end;

  // The bottleneck adds the projected input to the second pointwise convolution.
  Skip:=Conv(Value,'bottleneck_block.shortcut',8192,1,1,Empty);
  Other:=Map(Value,'bottleneck_block.act');
  Drop(Value);
  Value:=Conv(Other,'bottleneck_block.conv1',8192,1,1,Empty);
  Drop(Other);
  Other:=Map(Value,'bottleneck_block.act2');
  Drop(Value);
  Value:=Conv(Other,'bottleneck_block.conv2',8192,1,1,Skip);
  Drop(Other);
  Drop(Skip);
  Pair:=Map(Value,'',1);
  Drop(Value);
  Block(Pair,'pre_split_block.',2048,1,1);

  // The decoder shares all seven upsampling stages between channels.
  for Side:=0 to 1 do begin
   Value:=Map(Pair,'',2,Side);
   for Index:=0 to Stages-1 do begin
    Block(Value,('decoder_stream.'+IntToStr(Index))+'.',Widths[Index],1+ord(Index<2),Freq[Index]);
   end;
   Other:=Conv(Value,'output_conv',2,7,7,Empty);
   Drop(Value);
   if assigned(fContext) then begin
    Synthesize(Other,(aDone-aStart)*1920,(aLimit-aDone)*1920,((Side*(length(aLatents) div 128))+aDone)*1920);
   end else begin
    Wave:=PasLLMInverseSTFT4096(Other.Data,480);
    Move(Wave[0],result[Side*length(Wave)],length(Wave)*4);
   end;
   Drop(Other);
  end;
  Drop(Pair);
  Submit:=true;
 finally
  if assigned(fContext) then begin
   fBackend.EndKernelBatch(Submit);
  end;
 end;

end;

// The final tile is aligned to the last latent and may overlap by more than 32 frames.
function TPasLLMFlashDecoder.Decode(const aLatents:TPasLLMFloatDynamicArray;
                                   const aDevice:TPasLLMGPUBuffer):TPasLLMFloatDynamicArray;
var Frames,Start,Count,Done,Limit,Side:TPasLLMInt32;
    Tile:TPasLLMFloatDynamicArray;
begin

 // The input must contain complete 128-channel latent frames.
 if (length(aLatents)=0) or ((length(aLatents) mod 128)<>0) or (length(aLatents)>15000*128) then begin
  raise EArgumentException.Create('Expected 1 to 15000 Flash frames of 128 channels');
 end;
 Frames:=length(aLatents) div 128;
 result:=nil;
 SetLength(result,Frames*3840);
 Start:=0;
 Done:=0;

 // Both output channels share one readback at the window boundary.
 if assigned(fContext) then begin
  fContext.Lock.Acquire;
 end;
 try
  if assigned(fContext) then begin
   if assigned(aDevice) and (aDevice.Size<TPasLLMSizeUInt(length(aLatents)*4)) then begin
    raise EArgumentException.Create('Truncated device latent buffer');
   end;
   if (not assigned(fPCM)) or (fPCM.Size<TPasLLMSizeUInt(length(result)*4)) then begin
    FreeAndNil(fPCM);
    fPCM:=fContext.AllocateBuffer(length(result)*4,TPasLLMGPUBufferUsage.DeviceLocal);
   end;
  end;

  // Only samples outside the next tile's overlap are committed.
  while Done<Frames do begin
   Count:=min(128,Frames-Start);
   Limit:=Start+Count;
   if Limit<Frames then begin
    dec(Limit,16);
   end;
   Tile:=DecodeTile(aLatents,aDevice,Start,Count,Done,Limit);
   if not assigned(fContext) then begin
    for Side:=0 to 1 do begin
     Move(Tile[(((Side*Count)+Done)-Start)*1920],result[((Side*Frames)+Done)*1920],((Limit-Done)*1920)*4);
    end;
   end;
   Done:=Limit;
   Start:=min(Start+96,Frames-128);
  end;
  if assigned(fContext) then begin
   fContext.ReadBuffer(fPCM,0,pointer(result),length(result)*4);
  end;
 finally
  if assigned(fContext) then begin
   fContext.Lock.Release;
  end;
 end;

end;

end.
