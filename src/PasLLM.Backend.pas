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
unit PasLLM.Backend;
{$i PasLLM.inc}

interface

uses SysUtils,
     Classes,
     Math,
     PasLLM.Types,
     PasLLM.Tensor,
     PasLLM.Graph;

type EPasLLMBackend=class(Exception);

     TPasLLMOffload=record
      const AllLayers=-1;
            HalfLayers=-2;
      class function UsesDevice(const aLayer,aCount,aDeviceLayers:TPasLLMInt32):Boolean; static;
     end;

     { TPasLLMBackend }
     TPasLLMBackend=class
      private
       fName:TPasLLMUTF8String;
      public
       constructor Create; virtual;
       destructor Destroy; override;
       // True if this backend can compute the given node
       function Supports(const aTensor:TPasLLMGraphTensor):Boolean; virtual; abstract;
       // Computes the given node into its data, the data of all sources is valid
       procedure Compute(const aTensor:TPasLLMGraphTensor); virtual; abstract;
       procedure ComputeReference(const aTensor:TPasLLMGraphTensor;const aTarget:TPasLLMBackend); virtual;
       // Called before the nodes of an execution with the size of the buffer plan, after the data of all nodes is resolved
       procedure BeginGraph(const aGraph:TPasLLMGraph;const aBufferSize:TPasLLMSizeInt); virtual;
       // Called after the last node of an execution, also when it failed
       procedure EndGraph(const aGraph:TPasLLMGraph); virtual;
       // True if ExecuteGraph computes a whole graph in one go, which the executor then prefers outside the compare mode
       function CanExecuteGraph:Boolean; virtual;
       // Computes all nodes of the graph in their order
       procedure ExecuteGraph(const aGraph:TPasLLMGraph); virtual;
       procedure ExecuteRange(const aGraph:TPasLLMGraph;const aFirst,aLast:TPasLLMInt32); virtual;
       procedure UploadNode(const aTensor:TPasLLMGraphTensor); virtual;
       procedure UpdateMirror(const aTensor:TPasLLMGraphTensor); virtual;
       procedure DownloadNode(const aTensor:TPasLLMGraphTensor); virtual;
       // Brings host memory up to date with the copy the backend keeps of it, for a backend with its own memory
       procedure ReadBackHostData(const aData:Pointer;const aSize:TPasLLMSizeInt); virtual;
       // Tells the backend that host memory it may keep a copy of was changed by the host
       procedure HostDataChanged(const aData:Pointer;const aSize:TPasLLMSizeInt); virtual;
       // Release a mirror before its host allocation moves or is freed.
       procedure ReleaseHostMirror(const aData:Pointer;const aReadBack:boolean); virtual;
      public
       property Name:TPasLLMUTF8String read fName write fName;
     end;

     TPasLLMBackends=array of TPasLLMBackend;

     // Reports the first node whose result differs between the backend and the reference beyond the tolerance
     TPasLLMGraphExecutorOnCompareMismatch=procedure(const aTensor:TPasLLMGraphTensor;const aMaximumAbsoluteDifference,aRelativeRMS:TPasLLMDouble) of object;

     TPasLLMGraphExecutorFreeBlock=record
      Offset:TPasLLMSizeInt;
      Size:TPasLLMSizeInt;
     end;
     PPasLLMGraphExecutorFreeBlock=^TPasLLMGraphExecutorFreeBlock;

     TPasLLMGraphExecutorFreeBlocks=array of TPasLLMGraphExecutorFreeBlock;

     TPasLLMGraphTransfers=record
      Nodes:TPasLLMGraphTensors;
      Count:TPasLLMInt32;
      procedure Append(const aNode:TPasLLMGraphTensor);
     end;

     TPasLLMGraphSegment=record
      Backend:TPasLLMBackend;
      First:TPasLLMInt32;
      Last:TPasLLMInt32;
      Uploads:TPasLLMGraphTransfers;
      Downloads:TPasLLMGraphTransfers;
     end;
     TPasLLMGraphSegments=array of TPasLLMGraphSegment;

     { TPasLLMGraphExecutor }
     TPasLLMGraphExecutor=class
      private
       fBackend:TPasLLMBackend; // Primary backend
       fHostBackend:TPasLLMBackend;
       fDeviceLayers:TPasLLMInt32;
       fSegments:TPasLLMGraphSegments;
       fCountSegments:TPasLLMInt32;
       fNeedsHost:Boolean;
       fReferenceBackend:TPasLLMBackend; // Backend each node is checked against in compare mode, nil to disable
       fBuffer:Pointer; // Memory of all intermediate tensors
       fBufferSize:TPasLLMSizeInt; // Size of fBuffer in bytes
       fRequiredBufferSize:TPasLLMSizeInt; // Size the last plan needs
       fFreeBlocks:TPasLLMGraphExecutorFreeBlocks; // Free list of the buffer planning
       fCountFreeBlocks:TPasLLMInt32;
       fScratch:TPasLLMUInt8DynamicArray; // Result of the reference backend in compare mode
       fCompareRelativeRMSTolerance:TPasLLMDouble; // Tolerance of the compare mode
       fCompareMismatchFound:Boolean; // True once a node exceeded the tolerance during the current execution
       fOnCompareMismatch:TPasLLMGraphExecutorOnCompareMismatch;
       function StorageOf(const aTensor:TPasLLMGraphTensor):TPasLLMGraphTensor;
       function Allocate(const aSize:TPasLLMSizeInt):TPasLLMSizeInt;
       procedure Release(const aOffset,aSize:TPasLLMSizeInt);
       procedure ResolveData(const aTensor:TPasLLMGraphTensor);
       procedure ComputeChecked(const aBackend:TPasLLMBackend;const aTensor:TPasLLMGraphTensor);
       procedure PlanSegments(const aGraph:TPasLLMGraph);
       procedure ExecuteSegments(const aGraph:TPasLLMGraph);
      public
       constructor Create(const aBackend:TPasLLMBackend); reintroduce;
       destructor Destroy; override;
       class function HasSideEffects(const aTensor:TPasLLMGraphTensor):Boolean; static;
       procedure Plan(const aGraph:TPasLLMGraph);
       procedure Execute(const aGraph:TPasLLMGraph);
      public
       property Backend:TPasLLMBackend read fBackend;
       property HostBackend:TPasLLMBackend read fHostBackend write fHostBackend;
       property DeviceLayers:TPasLLMInt32 read fDeviceLayers write fDeviceLayers;
       property CountSegments:TPasLLMInt32 read fCountSegments;
       property ReferenceBackend:TPasLLMBackend read fReferenceBackend write fReferenceBackend;
       property RequiredBufferSize:TPasLLMSizeInt read fRequiredBufferSize;
       property CompareRelativeRMSTolerance:TPasLLMDouble read fCompareRelativeRMSTolerance write fCompareRelativeRMSTolerance;
       property CompareMismatchFound:Boolean read fCompareMismatchFound;
       property OnCompareMismatch:TPasLLMGraphExecutorOnCompareMismatch read fOnCompareMismatch write fOnCompareMismatch;
     end;

implementation

const BufferAlignment=64;

// Place a suffix of complete layers on the device. Shared input and output stages have index -1.
class function TPasLLMOffload.UsesDevice(const aLayer,aCount,aDeviceLayers:TPasLLMInt32):Boolean;
var Count:TPasLLMInt32;
begin
 if aDeviceLayers=HalfLayers then begin
  Count:=(aCount div 2)+(aCount mod 2);
 end else if aDeviceLayers=AllLayers then begin
  result:=true;
  exit;
 end else if aDeviceLayers<0 then begin
  raise EPasLLMBackend.Create('Invalid device layer count '+IntToStr(aDeviceLayers));
 end else begin
  Count:=aDeviceLayers;
 end;
 result:=(Count>0) and ((Count>=aCount) or ((aLayer>=(aCount-Count)) and (aLayer<aCount)));
end;

// Retain transfer list capacity between forward passes.
procedure TPasLLMGraphTransfers.Append(const aNode:TPasLLMGraphTensor);
begin
 if Count>=length(Nodes) then begin
  SetLength(Nodes,(Count*2)+8);
 end;
 Nodes[Count]:=aNode;
 inc(Count);
end;

{ TPasLLMBackend }

constructor TPasLLMBackend.Create;
begin
 inherited Create;
 fName:='';
end;

destructor TPasLLMBackend.Destroy;
begin
 inherited Destroy;
end;

procedure TPasLLMBackend.ComputeReference(const aTensor:TPasLLMGraphTensor;const aTarget:TPasLLMBackend);
begin
 Compute(aTensor);
end;

procedure TPasLLMBackend.BeginGraph(const aGraph:TPasLLMGraph;const aBufferSize:TPasLLMSizeInt);
begin
end;

procedure TPasLLMBackend.EndGraph(const aGraph:TPasLLMGraph);
begin
end;

function TPasLLMBackend.CanExecuteGraph:Boolean;
begin
 result:=false;
end;

procedure TPasLLMBackend.ReadBackHostData(const aData:Pointer;const aSize:TPasLLMSizeInt);
begin
end;

procedure TPasLLMBackend.HostDataChanged(const aData:Pointer;const aSize:TPasLLMSizeInt);
begin
end;

procedure TPasLLMBackend.ReleaseHostMirror(const aData:Pointer;const aReadBack:boolean);
begin
end;

procedure TPasLLMBackend.ExecuteGraph(const aGraph:TPasLLMGraph);
begin
 ExecuteRange(aGraph,0,aGraph.Count-1);
end;

procedure TPasLLMBackend.UploadNode(const aTensor:TPasLLMGraphTensor);
begin
end;

procedure TPasLLMBackend.DownloadNode(const aTensor:TPasLLMGraphTensor);
begin
end;

procedure TPasLLMBackend.UpdateMirror(const aTensor:TPasLLMGraphTensor);
begin
end;

procedure TPasLLMBackend.ExecuteRange(const aGraph:TPasLLMGraph;const aFirst,aLast:TPasLLMInt32);
var Index:TPasLLMInt32;
    Tensor:TPasLLMGraphTensor;
begin
 for Index:=aFirst to aLast do begin
  Tensor:=aGraph[Index];
  case Tensor.Operation of
   TPasLLMGraphOperation.None,
   TPasLLMGraphOperation.View:begin
   end;
   else begin
    Compute(Tensor);
   end;
  end;
 end;
end;

{ TPasLLMGraphExecutor }

constructor TPasLLMGraphExecutor.Create(const aBackend:TPasLLMBackend);
begin
 inherited Create;
 fBackend:=aBackend;
 fDeviceLayers:=TPasLLMOffload.AllLayers;
 fReferenceBackend:=nil;
 fBuffer:=nil;
 fBufferSize:=0;
 fRequiredBufferSize:=0;
 fFreeBlocks:=nil;
 fCountFreeBlocks:=0;
 fScratch:=nil;
 fCompareRelativeRMSTolerance:=1e-4;
 fCompareMismatchFound:=false;
 fOnCompareMismatch:=nil;
end;

destructor TPasLLMGraphExecutor.Destroy;
begin
 if assigned(fBuffer) then begin
  FreeMem(fBuffer);
  fBuffer:=nil;
 end;
 fFreeBlocks:=nil;
 fScratch:=nil;
 inherited Destroy;
end;

// Operations whose result is written into memory owned by a source
class function TPasLLMGraphExecutor.HasSideEffects(const aTensor:TPasLLMGraphTensor):Boolean;
begin
 case aTensor.Operation of
  TPasLLMGraphOperation.Copy,
  TPasLLMGraphOperation.RotateSinks:begin
   result:=true;
  end;
  else begin
   result:=false;
  end;
 end;
end;

// The tensor that owns the memory of the given tensor: views, copies and in-place rotations share their target
function TPasLLMGraphExecutor.StorageOf(const aTensor:TPasLLMGraphTensor):TPasLLMGraphTensor;
begin
 result:=aTensor;
 repeat
  case result.Operation of
   TPasLLMGraphOperation.View,
   TPasLLMGraphOperation.RotateSinks:begin
    result:=result.Sources[0];
   end;
   TPasLLMGraphOperation.Copy:begin
    result:=result.Sources[1];
   end;
   else begin
    break;
   end;
  end;
 until false;
end;

// First fit in the free list, splitting the block
function TPasLLMGraphExecutor.Allocate(const aSize:TPasLLMSizeInt):TPasLLMSizeInt;
var Index,BestIndex:TPasLLMInt32;
    Block:PPasLLMGraphExecutorFreeBlock;
begin
 BestIndex:=-1;
 for Index:=0 to fCountFreeBlocks-1 do begin
  if fFreeBlocks[Index].Size>=aSize then begin
   if (BestIndex<0) or (fFreeBlocks[Index].Size<fFreeBlocks[BestIndex].Size) then begin
    BestIndex:=Index;
   end;
  end;
 end;

 // Take the smallest free block that fits or extend the arena.
 if BestIndex>=0 then begin
  Block:=@fFreeBlocks[BestIndex];
  result:=Block^.Offset;
  inc(Block^.Offset,aSize);
  dec(Block^.Size,aSize);
  if Block^.Size=0 then begin
   for Index:=BestIndex to fCountFreeBlocks-2 do begin
    fFreeBlocks[Index]:=fFreeBlocks[Index+1];
   end;
   dec(fCountFreeBlocks);
  end;
 end else begin
  // Grow the end of the buffer, merging a free block that ends there
  result:=fRequiredBufferSize;
  if (fCountFreeBlocks>0) and ((fFreeBlocks[fCountFreeBlocks-1].Offset+fFreeBlocks[fCountFreeBlocks-1].Size)=fRequiredBufferSize) then begin
   result:=fFreeBlocks[fCountFreeBlocks-1].Offset;
   inc(fRequiredBufferSize,aSize-fFreeBlocks[fCountFreeBlocks-1].Size);
   dec(fCountFreeBlocks);
  end else begin
   inc(fRequiredBufferSize,aSize);
  end;
 end;
end;

// Returns a block to the free list, which is kept sorted by offset and merged with its neighbors
procedure TPasLLMGraphExecutor.Release(const aOffset,aSize:TPasLLMSizeInt);
var Index,InsertIndex:TPasLLMInt32;
begin
 InsertIndex:=0;
 while (InsertIndex<fCountFreeBlocks) and (fFreeBlocks[InsertIndex].Offset<aOffset) do begin
  inc(InsertIndex);
 end;
 if length(fFreeBlocks)<=fCountFreeBlocks then begin
  SetLength(fFreeBlocks,(fCountFreeBlocks*2)+16);
 end;

 // Open the insertion slot in the ordered free list.
 for Index:=fCountFreeBlocks downto InsertIndex+1 do begin
  fFreeBlocks[Index]:=fFreeBlocks[Index-1];
 end;
 fFreeBlocks[InsertIndex].Offset:=aOffset;
 fFreeBlocks[InsertIndex].Size:=aSize;
 inc(fCountFreeBlocks);

 // Merge with the following block
 if ((InsertIndex+1)<fCountFreeBlocks) and
    ((fFreeBlocks[InsertIndex].Offset+fFreeBlocks[InsertIndex].Size)=fFreeBlocks[InsertIndex+1].Offset) then begin
  inc(fFreeBlocks[InsertIndex].Size,fFreeBlocks[InsertIndex+1].Size);
  for Index:=InsertIndex+1 to fCountFreeBlocks-2 do begin
   fFreeBlocks[Index]:=fFreeBlocks[Index+1];
  end;
  dec(fCountFreeBlocks);
 end;

 // Merge with the preceding block
 if (InsertIndex>0) and
    ((fFreeBlocks[InsertIndex-1].Offset+fFreeBlocks[InsertIndex-1].Size)=fFreeBlocks[InsertIndex].Offset) then begin
  inc(fFreeBlocks[InsertIndex-1].Size,fFreeBlocks[InsertIndex].Size);
  for Index:=InsertIndex to fCountFreeBlocks-2 do begin
   fFreeBlocks[Index]:=fFreeBlocks[Index+1];
  end;
  dec(fCountFreeBlocks);
 end;
end;

// Track the last writer of each storage, including writes through a view or an in-place operation.
procedure TPasLLMGraphExecutor.PlanSegments(const aGraph:TPasLLMGraph);
type TResidency=record
      Writer:TPasLLMInt32;
      HostValid:Boolean;
      DeviceValid:Boolean;
     end;
     TResidencies=array of TResidency;
var States:TResidencies;
    Index,SourceIndex,Segment:TPasLLMInt32;
    Node,Root:TPasLLMGraphTensor;
    Backend:TPasLLMBackend;
    State:^TResidency;
begin
 fCountSegments:=0;
 if not assigned(fHostBackend) then begin
  exit;
 end;
 if not fNeedsHost then begin
  fCountSegments:=1;
  exit;
 end;

 // Start with the data supplied by the caller and skip nodes that only describe a view.
 States:=nil;
 SetLength(States,aGraph.Count);
 Segment:=-1;
 for Index:=0 to aGraph.Count-1 do begin
  Node:=aGraph[Index];
  if Node.Operation=TPasLLMGraphOperation.None then begin
   State:=@States[Index];
   State^.HostValid:=true;
   State^.DeviceValid:=true;
   continue;
  end;
  if Node.Operation=TPasLLMGraphOperation.View then begin
   continue;
  end;

  // Metadata nodes between two operations do not split their command batch.
  if Node.BackendTag=0 then begin
   Backend:=fBackend;
  end else begin
   Backend:=fHostBackend;
  end;
  if (Segment<0) or (fSegments[Segment].Backend<>Backend) then begin
   Segment:=fCountSegments;
   inc(fCountSegments);
   if fCountSegments>length(fSegments) then begin
    SetLength(fSegments,(Segment*2)+8);
   end;
   fSegments[Segment].Backend:=Backend;
   fSegments[Segment].First:=Index;
   fSegments[Segment].Uploads.Count:=0;
   fSegments[Segment].Downloads.Count:=0;
  end;
  fSegments[Segment].Last:=Index;

  // Make the storage current on the reader before either backend reuses its buffer slot.
  for SourceIndex:=0 to Node.CountSources-1 do begin
   if assigned(Node.Sources[SourceIndex]) then begin
    Root:=Node.Sources[SourceIndex].Storage;
    State:=@States[Root.Index];
    if (Backend=fBackend) and (not State^.DeviceValid) then begin
     fSegments[Segment].Uploads.Append(Root);
     State^.DeviceValid:=true;
    end else if (Backend=fHostBackend) and (not State^.HostValid) then begin
     fSegments[State^.Writer].Downloads.Append(Root);
     State^.HostValid:=true;
    end;
   end;
  end;

  // External buffers survive this execution. Synchronize only the part written, including KV-cache rows.
  Root:=Node.Storage;
  State:=@States[Root.Index];
  State^.Writer:=Segment;
  State^.HostValid:=Backend=fHostBackend;
  State^.DeviceValid:=Backend=fBackend;
  if Root.Role=TPasLLMGraphTensorRole.External then begin
   fSegments[Segment].Downloads.Append(Node);
  end;
 end;

 // Return live graph outputs to the host after the device section that last wrote their storage.
 for Index:=0 to aGraph.Count-1 do begin
  Node:=aGraph[Index];
  if Node.IsOutput then begin
   Root:=Node.Storage;
   State:=@States[Root.Index];
   if (Root.Role<>TPasLLMGraphTensorRole.External) and (not State^.HostValid) then begin
    fSegments[State^.Writer].Downloads.Append(Root);
    State^.HostValid:=true;
   end;
  end;
 end;
end;

procedure TPasLLMGraphExecutor.Plan(const aGraph:TPasLLMGraph);
var Index,SourceIndex:TPasLLMInt32;
    Tensor,Source,Storage:TPasLLMGraphTensor;
    Selected:TPasLLMBackend;
    Size:TPasLLMSizeInt;
begin

 // Storage owner of every node, and the last node reading each storage
 fNeedsHost:=false;
 for Index:=0 to aGraph.Count-1 do begin
  Tensor:=aGraph[Index];
  Storage:=StorageOf(Tensor);
  Tensor.Storage:=Storage;
  Tensor.LastUse:=Index;
  Selected:=fBackend;
  Tensor.BackendTag:=0;
  if assigned(fHostBackend) and ((not TPasLLMOffload.UsesDevice(Tensor.LayerIndex,aGraph.CountLayers,fDeviceLayers)) or
                                 (not fBackend.Supports(Tensor))) then begin
   Selected:=fHostBackend;
   Tensor.BackendTag:=1;
   if not (Tensor.Operation in [TPasLLMGraphOperation.None,TPasLLMGraphOperation.View]) then begin
    fNeedsHost:=true;
   end;
  end;
  if not Selected.Supports(Tensor) then begin
   raise EPasLLMBackend.Create('Backend "'+Selected.Name+'" cannot compute node '+IntToStr(Tensor.Index)+' "'+Tensor.Name+'", operation '+
                               IntToStr(ord(Tensor.Operation))+' with data type '+PasLLMTensorDataTypes[Tensor.DataType].Name);
  end;
 end;

 // Extend each storage lifetime to its last reader or requested output.
 for Index:=0 to aGraph.Count-1 do begin
  Tensor:=aGraph[Index];
  if Tensor.IsOutput then begin
   Tensor.Storage.LastUse:=aGraph.Count;
  end;

  // Account for every source storage read by this operation.
  for SourceIndex:=0 to Tensor.CountSources-1 do begin
   Source:=Tensor.Sources[SourceIndex];
   if assigned(Source) and (Source.Storage.LastUse<Index) then begin
    Source.Storage.LastUse:=Index;
   end;
  end;
  if Tensor.Storage.LastUse<Index then begin
   Tensor.Storage.LastUse:=Index;
  end;
 end;

 PlanSegments(aGraph);

 // Offsets of the intermediate storages, freed after their last reader
 fCountFreeBlocks:=0;
 fRequiredBufferSize:=0;
 for Index:=0 to aGraph.Count-1 do begin
  Tensor:=aGraph[Index];
  if (Tensor.Storage=Tensor) and (Tensor.Role=TPasLLMGraphTensorRole.Intermediate) and (Tensor.Operation<>TPasLLMGraphOperation.None) then begin
   Size:=(Tensor.DataSize+(BufferAlignment-1)) and (not TPasLLMSizeInt(BufferAlignment-1));
   Tensor.BufferSize:=Size;
   Tensor.BufferOffset:=Allocate(Size);
  end;

  // Release source storage when this node finishes its last read.
  for SourceIndex:=0 to Tensor.CountSources-1 do begin
   Source:=Tensor.Sources[SourceIndex];
   if assigned(Source) then begin
    Storage:=Source.Storage;
    if (Storage.LastUse=Index) and (Storage.BufferSize>0) then begin
     Release(Storage.BufferOffset,Storage.BufferSize);
     Storage.BufferSize:=0;
    end;
   end;
  end;
  if (Tensor.Storage=Tensor) and (Tensor.LastUse=Index) and (Tensor.BufferSize>0) then begin
   Release(Tensor.BufferOffset,Tensor.BufferSize);
   Tensor.BufferSize:=0;
  end;
 end;

 // The buffer only grows, so steady state executions do not allocate
 if fBufferSize<fRequiredBufferSize then begin
  if assigned(fBuffer) then begin
   FreeMem(fBuffer);
  end;
  fBufferSize:=(fRequiredBufferSize+65535) and (not TPasLLMSizeInt(65535));
  GetMem(fBuffer,fBufferSize);
 end;

end;

procedure TPasLLMGraphExecutor.ResolveData(const aTensor:TPasLLMGraphTensor);
begin
 case aTensor.Operation of
  TPasLLMGraphOperation.None:begin
   // Leaves bring their own data
  end;
  TPasLLMGraphOperation.View:begin
   aTensor.Data:=@PPasLLMUInt8Array(aTensor.Sources[0].Data)^[aTensor.ViewOffset];
  end;
  TPasLLMGraphOperation.Copy:begin
   aTensor.Data:=aTensor.Sources[1].Data;
  end;
  TPasLLMGraphOperation.RotateSinks:begin
   aTensor.Data:=aTensor.Sources[0].Data;
  end;
  else begin
   if aTensor.Role=TPasLLMGraphTensorRole.Intermediate then begin
    aTensor.Data:=@PPasLLMUInt8Array(fBuffer)^[aTensor.BufferOffset];
   end;
  end;
 end;
end;

// Compute the reference first so a cache write cannot change the inputs used on the host.
procedure TPasLLMGraphExecutor.ComputeChecked(const aBackend:TPasLLMBackend;const aTensor:TPasLLMGraphTensor);
var Rows,Columns,Size,Row,Offset,Count:TPasLLMSizeInt;
    Data,Actual,Expected:Pointer;
    Decoded,ReferenceDecoded:TPasLLMFloatDynamicArray;
    SumSquaredDifference,SumSquaredReference,MaximumDifference,RelativeRMS:TPasLLMDouble;
    ExactMismatch:Boolean;

 procedure Accumulate(const aActual,aExpected:PPasLLMFloatArray;const aCount:TPasLLMSizeInt);
 var Index:TPasLLMSizeInt;
     Value,ReferenceValue:TPasLLMFloat;
     Difference:TPasLLMDouble;
 begin
  for Index:=0 to aCount-1 do begin
   Value:=aActual^[Index];
   ReferenceValue:=aExpected^[Index];
   if IsNaN(Value) or IsInfinite(Value) or IsNaN(ReferenceValue) or IsInfinite(ReferenceValue) then begin
    if not ((IsNaN(Value) and IsNaN(ReferenceValue)) or ((not IsNaN(Value)) and (Value=ReferenceValue))) then begin
     ExactMismatch:=true;
    end;
   end else begin
    Difference:=TPasLLMDouble(Value)-TPasLLMDouble(ReferenceValue);
    SumSquaredDifference:=SumSquaredDifference+(Difference*Difference);
    SumSquaredReference:=SumSquaredReference+(TPasLLMDouble(ReferenceValue)*TPasLLMDouble(ReferenceValue));
    MaximumDifference:=Max(MaximumDifference,abs(Difference));
   end;
  end;
 end;

 procedure DecodeRow(const aData:Pointer;var aValues:TPasLLMFloatDynamicArray);
 var Tensor:TPasLLMTensor;
 begin
  SetLength(aValues,Columns);
  Tensor:=TPasLLMTensor.Create(aData,aTensor.DataType,[Columns]);
  try
   Tensor.Dequantize(Pointer(aValues),Columns);
  finally
   FreeAndNil(Tensor);
  end;
 end;

begin
 Rows:=aTensor.CountRows;
 Columns:=aTensor.Counts[0];
 if aTensor.Operation=TPasLLMGraphOperation.RotateSinks then begin
  Rows:=aTensor.IntegerParameters[PasLLMGraphRotateSinksCount];
 end;
 if (Rows=0) or (Columns=0) then begin
  aBackend.Compute(aTensor);
  exit;
 end;

 // A view may leave gaps or permute its outer strides. Reserve the entire addressed span.
 Data:=aTensor.Data;
 if aTensor.IsContiguous then begin
  Size:=Rows*aTensor.RowSize;
 end else begin
  Size:=TPasLLMSizeInt(TPasLLMPtrUInt(aTensor.RowPointerAt(aTensor.CountRows-1))-TPasLLMPtrUInt(Data))+aTensor.RowSize;
 end;
 if length(fScratch)<Size then begin
  SetLength(fScratch,Size);
 end;

 // Sink rotation consumes its destination. Copy only the live input rows into the reference buffer.
 if aTensor.Operation=TPasLLMGraphOperation.RotateSinks then begin
  for Row:=0 to Rows-1 do begin
   Actual:=aTensor.RowPointerAt(Row);
   Offset:=TPasLLMSizeInt(TPasLLMPtrUInt(Actual)-TPasLLMPtrUInt(Data));
   Move(Actual^,fScratch[Offset],aTensor.RowSize);
  end;
 end;

 // Redirect reference writes, restore the destination and then run the selected backend.
 aTensor.Data:=@fScratch[0];
 try
  fReferenceBackend.ComputeReference(aTensor,aBackend);
 finally
  aTensor.Data:=Data;
 end;

 aBackend.Compute(aTensor);

 // Compare raw copies exactly. Packed numerical results use the same relative RMS as float results.
 Count:=Rows*Columns;
 SumSquaredDifference:=0.0;
 SumSquaredReference:=0.0;
 MaximumDifference:=0.0;
 ExactMismatch:=false;
 if aTensor.IsContiguous and CompareMem(Data,@fScratch[0],Size) then begin
  exit;
 end;
 for Row:=0 to Rows-1 do begin
  Actual:=aTensor.RowPointerAt(Row);
  Expected:=@fScratch[TPasLLMSizeInt(TPasLLMPtrUInt(Actual)-TPasLLMPtrUInt(Data))];
  if (aTensor.Operation=TPasLLMGraphOperation.Copy) or (aTensor.DataType=TPasLLMTensorDataType.I32) then begin
   if not CompareMem(Actual,Expected,aTensor.RowSize) then begin
    ExactMismatch:=true;
   end;
  end else if aTensor.DataType=TPasLLMTensorDataType.F32 then begin
   Accumulate(Actual,Expected,Columns);
  end else begin
   DecodeRow(Actual,Decoded);
   DecodeRow(Expected,ReferenceDecoded);
   Accumulate(Pointer(Decoded),Pointer(ReferenceDecoded),Columns);
  end;
 end;

 // Non-finite and byte-exact mismatches always exceed the numerical tolerance.
 if ExactMismatch then begin
  MaximumDifference:=Infinity;
  RelativeRMS:=Infinity;
 end else if Count>0 then begin
  RelativeRMS:=sqrt(SumSquaredDifference/Count)/Max(sqrt(SumSquaredReference/Count),1e-12);
 end else begin
  RelativeRMS:=0.0;
 end;

 // Report the first node outside the configured tolerance.
 if (RelativeRMS>fCompareRelativeRMSTolerance) and not fCompareMismatchFound then begin
  fCompareMismatchFound:=true;
  if assigned(fOnCompareMismatch) then begin
   fOnCompareMismatch(aTensor,MaximumDifference,RelativeRMS);
  end;
 end;
end;

// Run each contiguous section with its planned transfers, using individual dispatches for reference comparisons.
procedure TPasLLMGraphExecutor.ExecuteSegments(const aGraph:TPasLLMGraph);
var Segment,Index:TPasLLMInt32;
    Section:^TPasLLMGraphSegment;
    Node:TPasLLMGraphTensor;
begin
 for Segment:=0 to fCountSegments-1 do begin

  // Upload host results before submitting the first operation that uses them.
  Section:=@fSegments[Segment];
  for Index:=0 to Section^.Uploads.Count-1 do begin
   fBackend.UploadNode(Section^.Uploads.Nodes[Index]);
  end;

  // Keep the entire section in one batch unless its individual results are being checked.
  if assigned(fReferenceBackend) then begin
   for Index:=Section^.First to Section^.Last do begin
    Node:=aGraph[Index];
    if not (Node.Operation in [TPasLLMGraphOperation.None,TPasLLMGraphOperation.View]) then begin
     ComputeChecked(Section^.Backend,Node);
    end;
   end;
  end else begin
   Section^.Backend.ExecuteRange(aGraph,Section^.First,Section^.Last);
  end;

  // Publish device results and keep any existing mirror of host-written data current.
  for Index:=0 to Section^.Downloads.Count-1 do begin
   Node:=Section^.Downloads.Nodes[Index];
   if Section^.Backend=fBackend then begin
    fBackend.DownloadNode(Node);
   end else begin
    fBackend.UpdateMirror(Node);
   end;
  end;
 end;
end;

procedure TPasLLMGraphExecutor.Execute(const aGraph:TPasLLMGraph);
var Index:TPasLLMInt32;
    Tensor:TPasLLMGraphTensor;
begin
 fCompareMismatchFound:=false;
 for Index:=0 to aGraph.Count-1 do begin
  ResolveData(aGraph[Index]);
 end;

 // A host-only plan needs no device command queue or temporary allocations.
 if fNeedsHost and ((fCountSegments=0) or ((fCountSegments=1) and (fSegments[0].Backend=fHostBackend))) then begin
  ExecuteSegments(aGraph);
  exit;
 end;

 // Keep the backend resources live until the final result has been transferred.
 fBackend.BeginGraph(aGraph,fRequiredBufferSize);
 try
  if fNeedsHost then begin
   ExecuteSegments(aGraph);
  end else if fBackend.CanExecuteGraph and not assigned(fReferenceBackend) then begin
   fBackend.ExecuteGraph(aGraph);
  end else begin
   // Node by node, so that the compare mode can check each one
   for Index:=0 to aGraph.Count-1 do begin
    Tensor:=aGraph[Index];
    case Tensor.Operation of
     TPasLLMGraphOperation.None,
     TPasLLMGraphOperation.View:begin
     end;
     else begin
      if assigned(fReferenceBackend) then begin
       ComputeChecked(fBackend,Tensor);
      end else begin
       fBackend.Compute(Tensor);
      end;
     end;
    end;
   end;
  end;
 finally
  fBackend.EndGraph(aGraph);
 end;
end;

end.
