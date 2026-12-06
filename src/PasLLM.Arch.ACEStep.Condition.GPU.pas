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
unit PasLLM.Arch.ACEStep.Condition.GPU;
{$i PasLLM.inc}

interface

uses SysUtils,Classes,PasMP,PasLLM.Types,PasLLM.Tensor,PasLLM.Backend.GPU,PasLLM.Arch.ACEStep.Condition.Layers;

// Conditioning tensor operations recorded on a GPU compute backend.
type { TPasLLMCondLayersGPU }
     TPasLLMCondLayersGPU=class(TPasLLMCondLayers)
      private
       fBackend:TPasLLMBackendGPU;
       fBuffers:TList;
       function Allocate(const aRows,aWidth:TPasLLMInt32):TPasLLMCondTensor;
       procedure Matrix(const aLeft,aRight,aTarget:TPasLLMCondTensor;const aRows,aColumns,aDepth,
                        aLeftOffset,aLeftStride,aRightOffset,aRightInner,aRightColumn,aTargetOffset:TPasLLMInt32);
      public
       constructor Create(const aBackend:TPasLLMBackendGPU;const aHostPool:TPasMP=nil); reintroduce;
       destructor Destroy; override;
       property Backend:TPasLLMBackendGPU read fBackend;
       function LoadWeight(const aData:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32;
                           const aOwner:TObject):TPasLLMCondTensor;
       function LoadWeightView(const aData:pointer;const aRows,aWidth:TPasLLMInt32;const aOwner:TObject):TPasLLMCondTensor;
       function FullAttention(const aQ,aK,aV:TPasLLMCondTensor;const aHeadSize:TPasLLMInt32):TPasLLMCondTensor;
       function ProjectVector(const aInput,aWeight:TPasLLMCondTensor;const aSoftCap:TPasLLMFloat=0.0):TPasLLMCondTensor;
       function CausalAttention(const aQ:TPasLLMCondTensor;const aKeys,aValues:TPasLLMGPUBuffer;
                                const aKVWidth,aHeadSize,aPosition,aValueOffset:TPasLLMInt32):TPasLLMCondTensor;
       procedure BeginLayer; override;
       procedure EndLayer; override;
       function Load(const aData:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32):TPasLLMCondTensor; override;
       function Read(const aTensor:TPasLLMCondTensor):TPasLLMFloatDynamicArray; override;
       function Project(const aInput,aWeight:TPasLLMCondTensor):TPasLLMCondTensor; override;
       function ProjectPacked(const aInput:TPasLLMCondTensor;const aWeight:TPasLLMTensor;const aOwner:TObject):TPasLLMCondTensor; override;
       function DeviceMemoryBytes:TPasLLMUInt64; override;
       procedure ReleasePacked(const aOwner:TObject); override;
       function Norm(const aInput,aWeight:TPasLLMCondTensor):TPasLLMCondTensor; override;
       function Rotate(const aInput,aTable:TPasLLMCondTensor):TPasLLMCondTensor; override;
       function Attend(const aQ,aK,aV:TPasLLMCondTensor;const aMask:TPasLLMInt32DynamicArray;
                       const aCausal:boolean;const aRadius:TPasLLMInt32;const aWindow:TPasLLMInt32=0;const aBatch:TPasLLMInt32=1;
                       const aZeroMasked:boolean=false;const aProbabilities:PPasLLMFloatDynamicArray=nil):TPasLLMCondTensor; override;
       function ScaleAdd(const aInput,aScale,aAddend:TPasLLMCondTensor;const aUnitScale:boolean):TPasLLMCondTensor; override;
       function Combine(const aLeft,aRight:TPasLLMCondTensor;const aGate:boolean):TPasLLMCondTensor; override;
     end;

implementation

uses Math;

function Buffer(const aTensor:TPasLLMCondTensor):TPasLLMGPUBuffer;
begin
 result:=TPasLLMGPUBuffer(aTensor.Buffer);
end;

{ TPasLLMCondLayersGPU }

constructor TPasLLMCondLayersGPU.Create(const aBackend:TPasLLMBackendGPU;const aHostPool:TPasMP);
begin
 inherited Create(aHostPool);
 if not assigned(aBackend) then begin
  raise EArgumentException.Create('Missing GPU backend for conditioning');
 end;
 fBackend:=aBackend;
 fBuffers:=TList.Create;
end;

destructor TPasLLMCondLayersGPU.Destroy;
begin
 FreeAndNil(fBuffers);
 inherited Destroy;
end;

procedure TPasLLMCondLayersGPU.BeginLayer;
begin
 fBackend.GPUContext.Lock.Acquire;
end;

// Finish the layer's queued work before reusing its buffers.
procedure TPasLLMCondLayersGPU.EndLayer;
var Index:TPasLLMInt32;
    Item:TPasLLMGPUBuffer;
begin

 try
  for Index:=fBuffers.Count-1 downto 0 do begin
   Item:=TPasLLMGPUBuffer(fBuffers[Index]);
   FreeAndNil(Item);
  end;

  fBuffers.Clear;
 finally
  fBackend.GPUContext.Lock.Release;
 end;

end;

// Reserve device buffers for both guidance branches and their cached history.
function TPasLLMCondLayersGPU.Allocate(const aRows,aWidth:TPasLLMInt32):TPasLLMCondTensor;
var Count:TPasLLMSizeInt;
begin

 result:=Default(TPasLLMCondTensor);
 Count:=CondCount(aRows,aWidth);

 if TPasLLMUInt64(Count)>High(TPasLLMUInt32) then begin
  raise EArgumentException.Create('Conditioning tensor exceeds GPU index range');
 end;

 result.Buffer:=fBackend.GPUContext.AllocateBuffer(Count*SizeOf(TPasLLMFloat),TPasLLMGPUBufferUsage.DeviceLocal);
 fBuffers.Add(result.Buffer);
 result.Rows:=aRows;
 result.Width:=aWidth;

end;

function TPasLLMCondLayersGPU.Load(const aData:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32):TPasLLMCondTensor;
var Input:TPasLLMCondTensor;
begin
 Input:=inherited Load(aData,aWidth);
 result:=Allocate(Input.Rows,Input.Width);
 fBackend.GPUContext.WriteBuffer(Buffer(result),0,Pointer(aData),length(aData)*SizeOf(TPasLLMFloat));
end;

function TPasLLMCondLayersGPU.LoadWeight(const aData:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32;
                                         const aOwner:TObject):TPasLLMCondTensor;
var Input:TPasLLMCondTensor;
begin
 Input:=inherited Load(aData,aWidth);
 result:=LoadWeightView(Pointer(aData),Input.Rows,aWidth,aOwner);
end;

function TPasLLMCondLayersGPU.LoadWeightView(const aData:pointer;const aRows,aWidth:TPasLLMInt32;
                                            const aOwner:TObject):TPasLLMCondTensor;
var Limit:TPasLLMUInt64;
    Bytes:TPasLLMSizeInt;
begin

 Bytes:=CondCount(aRows,aWidth)*SizeOf(TPasLLMFloat);
 if not assigned(aData) then begin
  raise EArgumentException.Create('Missing floating-point projection weight');
 end;

 // Reserve a quarter of the device heap for activations and temporary projections.
 Limit:=(DeviceMemoryBytes div 4)*3;
 if assigned(aOwner) and (Limit>0) then begin
  result:=Default(TPasLLMCondTensor);
  result.Buffer:=fBackend.GPUContext.GetWeight(aData,Bytes,aOwner,Limit);
  if assigned(result.Buffer) then begin
   result.Rows:=aRows;
   result.Width:=aWidth;
   exit;
  end;
 end;

 result:=Allocate(aRows,aWidth);
 fBackend.GPUContext.WriteBuffer(Buffer(result),0,aData,Bytes);

end;

function TPasLLMCondLayersGPU.FullAttention(const aQ,aK,aV:TPasLLMCondTensor;const aHeadSize:TPasLLMInt32):TPasLLMCondTensor;
var Head,Offset:TPasLLMInt32;
    Scores:TPasLLMCondTensor;
begin

 if aHeadSize=128 then begin
  result:=Attend(aQ,aK,aV,nil,false,0);
  exit;
 end;
 if (aHeadSize<>64) or (aQ.Width<>aK.Width) or (aK.Width<>aV.Width) or
    (aK.Rows<>aV.Rows) or ((aQ.Width mod 64)<>0) then begin
  raise EArgumentException.Create('Invalid full attention shape');
 end;

 // The 64-wide softmax kernel applies the reciprocal square root of 64.
 result:=Allocate(aQ.Rows,aQ.Width);
 Scores:=Allocate(aQ.Rows,aK.Rows);
 for Head:=0 to (aQ.Width div aHeadSize)-1 do begin
  Offset:=Head*aHeadSize;
  Matrix(aQ,aK,Scores,aQ.Rows,aK.Rows,aHeadSize,Offset,aQ.Width,Offset,1,aK.Width,0);
  fBackend.DispatchKernel('demucssoftmax',[Buffer(Scores)],['keys'],[aK.Rows],aQ.Rows);
  Matrix(Scores,aV,result,aQ.Rows,aHeadSize,aK.Rows,0,aK.Rows,Offset,aV.Width,1,Offset);
 end;

end;

function TPasLLMCondLayersGPU.CausalAttention(const aQ:TPasLLMCondTensor;const aKeys,aValues:TPasLLMGPUBuffer;
                                               const aKVWidth,aHeadSize,aPosition,aValueOffset:TPasLLMInt32):TPasLLMCondTensor;
var Elements:TPasLLMInt64;
begin

 Elements:=(TPasLLMInt64(aPosition)+aQ.Rows)*aKVWidth;
 if ((aHeadSize<1) or (aHeadSize>384)) or ((aKVWidth<aHeadSize) or ((aKVWidth mod aHeadSize)<>0)) or
    ((aQ.Width<aKVWidth) or ((aQ.Width mod aKVWidth)<>0)) or ((aPosition<0) or (aValueOffset<0)) or
    ((aQ.Rows<1) or (not assigned(aKeys)) or (not assigned(aValues))) or
    (TPasLLMUInt64(Elements)>(aKeys.Size div SizeOf(TPasLLMFloat))) or
    (TPasLLMUInt64(Elements+aValueOffset)>(aValues.Size div SizeOf(TPasLLMFloat))) then begin
  raise EArgumentException.Create('Invalid cached GPU attention dimensions');
 end;

 // Each query sees the cached prefix and the preceding rows of this call.
 result:=Allocate(aQ.Rows,aQ.Width);
 fBackend.DispatchKernel('attention',[Buffer(aQ),aKeys,aValues,Buffer(result)],
                         ['headDim','queryHeads','keyValueHeads','position','maximumSequenceLength','causal','columns',
                          'qStride','kStride','vOffset','vStride','yStride'],
                         [aHeadSize,aQ.Width div aHeadSize,aKVWidth div aHeadSize,aPosition,aPosition+aQ.Rows,1,aQ.Rows,
                          aQ.Width,aKVWidth,aValueOffset,aKVWidth,result.Width],
                         aQ.Width div aHeadSize,min(aQ.Rows,65535),(aHeadSize+255) div 256);

end;

function TPasLLMCondLayersGPU.Read(const aTensor:TPasLLMCondTensor):TPasLLMFloatDynamicArray;
begin
 result:=nil;
 SetLength(result,CondCount(aTensor.Rows,aTensor.Width));
 fBackend.GPUContext.ReadBuffer(Buffer(aTensor),0,Pointer(result),length(result)*SizeOf(TPasLLMFloat));
end;

procedure TPasLLMCondLayersGPU.Matrix(const aLeft,aRight,aTarget:TPasLLMCondTensor;const aRows,aColumns,aDepth,
                                      aLeftOffset,aLeftStride,aRightOffset,aRightInner,aRightColumn,aTargetOffset:TPasLLMInt32);
begin
 fBackend.DispatchKernel('demucsmatrix',[Buffer(aLeft),Buffer(aRight),Buffer(aLeft),Buffer(aTarget)],
                         ['rows','columns','depth','leftBase','leftRow','leftInner','rightBase','rightInner','rightColumn','targetBase','targetRow'],
                         [aRows,aColumns,aDepth,aLeftOffset,aLeftStride,1,aRightOffset,aRightInner,aRightColumn,aTargetOffset,aTarget.Width],
                         (aColumns+15) div 16,(aRows+15) div 16);
end;

function TPasLLMCondLayersGPU.DeviceMemoryBytes:TPasLLMUInt64;
begin
 result:=fBackend.GPUContext.DeviceMemoryBytes;
end;

procedure TPasLLMCondLayersGPU.ReleasePacked(const aOwner:TObject);
begin
 fBackend.GPUContext.ReleaseWeights(aOwner);
end;

// Project rows with the weight matrix in its packed representation.
function TPasLLMCondLayersGPU.ProjectPacked(const aInput:TPasLLMCondTensor;const aWeight:TPasLLMTensor;const aOwner:TObject):TPasLLMCondTensor;
var PackedBuffer:TPasLLMGPUBuffer;
    Bytes:TPasLLMSizeInt;
    Format:TPasLLMUInt32;
    Limit:TPasLLMUInt64;
    Expanded:TPasLLMFloatDynamicArray;
begin

 case aWeight.DataType of
  TPasLLMTensorDataType.F32:begin
   Bytes:=aWeight.Size*SizeOf(TPasLLMFloat);
   Format:=0;
  end;
  TPasLLMTensorDataType.BF16:begin
   Bytes:=aWeight.Size*2;
   Format:=1;
  end;
  TPasLLMTensorDataType.Q80:begin
   Bytes:=(aWeight.Size div 32)*34;
   Format:=2;
  end;
  TPasLLMTensorDataType.F16:begin
   Bytes:=aWeight.Size*SizeOf(TPasLLMUInt16);
   Format:=3;
  end;
  TPasLLMTensorDataType.F8_E4M3:begin
   Bytes:=aWeight.Size;
   Format:=4;
  end;
  else begin
   raise EArgumentException.Create('Unsupported packed projection format');
  end;
 end;

 // The packed kernel addresses whole storage-buffer words.
 if (Bytes mod SizeOf(TPasLLMUInt32))<>0 then begin
  SetLength(Expanded,aWeight.Size);
  aWeight.Dequantize(Pointer(Expanded),aWeight.Size);
  result:=Project(aInput,Load(Expanded,aInput.Width));
  exit;
 end;

 PackedBuffer:=nil;
 Limit:=(DeviceMemoryBytes div 4)*3;
 if assigned(aOwner) and (Limit>0) then begin
  PackedBuffer:=fBackend.GPUContext.GetWeight(aWeight.Values,Bytes,aOwner,Limit);
 end;

 if not assigned(PackedBuffer) then begin
  PackedBuffer:=fBackend.GPUContext.AllocateBuffer(Bytes,TPasLLMGPUBufferUsage.DeviceLocal);
  fBuffers.Add(PackedBuffer);
  fBackend.GPUContext.WriteBuffer(PackedBuffer,0,aWeight.Values,Bytes);
 end;

 // Allocate the projected width and dispatch the matrix product.
 result:=Allocate(aInput.Rows,aWeight.Size div aInput.Width);
 if (Format=1) and (aInput.Rows<=2) and ((aInput.Width and 1)=0) then begin
  fBackend.DispatchKernel('condvector',[Buffer(aInput),PackedBuffer,Buffer(result)],['depth','count','branches','target1'],
                          [aInput.Width,result.Width,aInput.Rows,result.Width],(result.Width+3) div 4);
 end else begin
  fBackend.DispatchKernel('condproject',[Buffer(aInput),PackedBuffer,Buffer(result)],['rows','columns','depth','format'],
                          [result.Rows,result.Width,aInput.Width,Format],(result.Width+15) div 16,(result.Rows+15) div 16);
 end;

end;

function TPasLLMCondLayersGPU.Project(const aInput,aWeight:TPasLLMCondTensor):TPasLLMCondTensor;
begin
 result:=Allocate(aInput.Rows,aWeight.Rows);
 fBackend.DispatchKernel('condproject',[Buffer(aInput),Buffer(aWeight),Buffer(result)],['rows','columns','depth'],
                         [result.Rows,result.Width,aInput.Width],(result.Width+15) div 16,(result.Rows+15) div 16);
end;

// For one token the lanes cooperate on each dot product across the input width.
function TPasLLMCondLayersGPU.ProjectVector(const aInput,aWeight:TPasLLMCondTensor;const aSoftCap:TPasLLMFloat):TPasLLMCondTensor;
var Kernel:TPasLLMGPUKernel;
begin

 if (aInput.Rows<>1) or (aInput.Width<>aWeight.Width) then begin
  raise EArgumentException.Create('Invalid vector projection shape');
 end;

 result:=Allocate(1,aWeight.Rows);
 Kernel:=fBackend.GPUContext.GetKernel('condvector',[],[]);

 // Finish the projected rows on the device before returning the tile to the caller.
 fBackend.BeginKernelBatch;
 try
  fBackend.RecordKernel(Kernel,[Buffer(aInput),Buffer(aWeight),Buffer(result)],['depth','count','branches','floatWeights'],
                        [aInput.Width,result.Width,1,1],(result.Width+3) div 4);
  if aSoftCap>0.0 then begin
   fBackend.RecordSoftCap(Buffer(result),result.Width,aSoftCap);
  end;
 except
  fBackend.EndKernelBatch(false);
  raise;
 end;
 fBackend.EndKernelBatch(true);

end;

function TPasLLMCondLayersGPU.Norm(const aInput,aWeight:TPasLLMCondTensor):TPasLLMCondTensor;
var Rows:TPasLLMInt32;
    Epsilon:TPasLLMFloat;
begin
 result:=Allocate(aInput.Rows,aInput.Width);
 Rows:=aInput.Rows*(aInput.Width div aWeight.Width);
 Epsilon:=PasLLMCondEpsilon;
 fBackend.DispatchKernel('rmsnorm',[Buffer(aInput),Buffer(aWeight),Buffer(result)],
                         ['count','rows','xCount1','xCount2','xStride1','yCount1','yCount2','yStride1','epsilon'],
                         [aWeight.Width,Rows,Rows,1,aWeight.Width,Rows,1,aWeight.Width,PPasLLMUInt32(@Epsilon)^],min(Rows,65535));
end;

function TPasLLMCondLayersGPU.Rotate(const aInput,aTable:TPasLLMCondTensor):TPasLLMCondTensor;
var Heads:TPasLLMInt32;
begin
 result:=Allocate(aInput.Rows,aInput.Width);
 Heads:=aInput.Width div PasLLMCondHeadDim;
 fBackend.DispatchKernel('rope',[Buffer(aInput),Buffer(result),Buffer(aTable)],
                         ['headDim','heads','columns','nonInterleaved','aStride1','aStride2','yStride1','yStride2'],
                         [PasLLMCondHeadDim,Heads,aInput.Rows,1,PasLLMCondHeadDim,aInput.Width,PasLLMCondHeadDim,aInput.Width],
                         1,Heads,min(aInput.Rows,65535));
end;

// Compute grouped attention over the visible key and value rows.
function TPasLLMCondLayersGPU.Attend(const aQ,aK,aV:TPasLLMCondTensor;const aMask:TPasLLMInt32DynamicArray;
                                     const aCausal:boolean;const aRadius,aWindow,aBatch:TPasLLMInt32;const aZeroMasked:boolean;const aProbabilities:PPasLLMFloatDynamicArray):TPasLLMCondTensor;
var Scores,Mask:TPasLLMCondTensor;
    Head,Heads,Branch,Group,Rows,Keys,QueryOffset,KVOffset:TPasLLMInt32;
begin

 CondAttentionRows(aQ,aK,aV,aBatch,aWindow,length(aMask),Rows,Keys);
 result:=Allocate(aQ.Rows,aQ.Width);

 if aWindow>0 then begin
  fBackend.DispatchKernel('attention',[Buffer(aQ),Buffer(aK),Buffer(aV),Buffer(result)],
                          ['headDim','queryHeads','keyValueHeads','columns','maximumSequenceLength','sliding','windowType',
                           'chunkSize','qStride','kStride','vStride','yStride'],
                          [PasLLMCondHeadDim,aQ.Width div PasLLMCondHeadDim,aK.Width div PasLLMCondHeadDim,aQ.Rows,aK.Rows,
                           1,4,aWindow,aQ.Width,aK.Width,aV.Width,result.Width],aQ.Width div PasLLMCondHeadDim,min(aQ.Rows,65535));
  exit;
 end;

 // Allocate the score matrix for one query head.
 Scores:=Allocate(Rows,Keys);
 Mask:=aQ;

 // Offset both matrix products into the same branch to keep CFG activations on the device.
 Heads:=aQ.Width div PasLLMCondHeadDim;

 if assigned(aProbabilities) then begin
  SetLength(aProbabilities^,CondCount(aBatch*Heads,CondCount(Rows,Keys)));
 end;

 for Group:=0 to (aBatch*Heads)-1 do begin

  Head:=Group mod Heads;
  Branch:=Group div Heads;
  QueryOffset:=((Branch*Rows)*aQ.Width)+(Head*PasLLMCondHeadDim);
  KVOffset:=((Branch*Keys)*aK.Width)+((Head div (aQ.Width div aK.Width))*PasLLMCondHeadDim);

  if (Head=0) and (length(aMask)>0) then begin
   Mask:=Allocate(1,Keys);
   fBackend.GPUContext.WriteBuffer(Buffer(Mask),0,@aMask[Branch*Keys],Keys*SizeOf(TPasLLMInt32));
  end;

  Matrix(aQ,aK,Scores,Rows,Keys,PasLLMCondHeadDim,QueryOffset,aQ.Width,KVOffset,1,aK.Width,0);
  fBackend.DispatchKernel('condsoftmax',[Buffer(Scores),Buffer(Mask)],['rows','keys','causal','radius','masked','zeroMasked'],
                          [Rows,Keys,ord(aCausal),aRadius,ord(length(aMask)>0),ord(aZeroMasked)],min(Rows,65535));

  if assigned(aProbabilities) then begin
   fBackend.GPUContext.ReadBuffer(Buffer(Scores),0,@aProbabilities^[(Group*Rows)*Keys],CondCount(Rows,Keys)*SizeOf(TPasLLMFloat));
  end;

  Matrix(Scores,aV,result,Rows,PasLLMCondHeadDim,Keys,0,Keys,KVOffset,aV.Width,1,QueryOffset);

 end;

end;

function TPasLLMCondLayersGPU.ScaleAdd(const aInput,aScale,aAddend:TPasLLMCondTensor;const aUnitScale:boolean):TPasLLMCondTensor;
var Count:TPasLLMSizeInt;
begin
 result:=Allocate(aInput.Rows,aInput.Width);
 Count:=CondCount(aInput.Rows,aInput.Width);
 fBackend.DispatchKernel('ditscale',[Buffer(aInput),Buffer(aScale),Buffer(aAddend),Buffer(result)],
                         ['count','width','addCount','unitScale'],[Count,aScale.Width,aAddend.Rows*aAddend.Width,ord(aUnitScale)],
                         min(65535,(Count+255) div 256));
end;

// Combine corresponding tensor elements, applying the optional gate.
function TPasLLMCondLayersGPU.Combine(const aLeft,aRight:TPasLLMCondTensor;const aGate:boolean):TPasLLMCondTensor;
var Rows,Width:TPasLLMInt32;
begin

 Rows:=aLeft.Rows;
 Width:=aLeft.Width;
 result:=Allocate(Rows,Width);

 if aGate then begin
  fBackend.DispatchKernel('gated',[Buffer(aLeft),Buffer(aRight),Buffer(result)],
                          ['count','rows','aCount1','aCount2','aStride1','bCount1','bCount2','bStride1','yCount1','yCount2','yStride1'],
                          [Width,Rows,Rows,1,Width,Rows,1,Width,Rows,1,Width],(Width+255) div 256,min(Rows,65535));
 end else begin
  fBackend.DispatchKernel('add',[Buffer(aLeft),Buffer(aRight),Buffer(result),Buffer(aLeft)],
                          ['count','rows','aCount1','aCount2','aStride1','bCount1','bCount2','bStride1',
                           'yCount1','yCount2','yStride1','bRows','factor'],
                          [Width,Rows,Rows,1,Width,aRight.Rows,1,Width,Rows,1,Width,aRight.Rows,$3f800000],
                          (Width+255) div 256,min(Rows,65535));
 end;

end;

end.
