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
unit PasLLM.Graph;
{$i PasLLM.inc}

interface

uses SysUtils,
     Classes,
     PasLLM.Types,
     PasLLM.Tensor;

const PasLLMGraphMaximumDimensions=4;
      PasLLMGraphMaximumSources=4;
      PasLLMGraphMaximumIntegerParameters=12;
      PasLLMGraphMaximumFloatParameters=8;

      // Indices into the integer parameters of an attention node
      PasLLMGraphAttentionHeadDim=0;
      PasLLMGraphAttentionCountQueryHeads=1;
      PasLLMGraphAttentionCountKeyValueHeads=2;
      PasLLMGraphAttentionPosition=3;
      PasLLMGraphAttentionMaximumSequenceLength=4;
      PasLLMGraphAttentionType=5;
      PasLLMGraphAttentionSWAType=6;
      PasLLMGraphAttentionSlidingWindow=7;
      PasLLMGraphAttentionChunkSize=8;
      PasLLMGraphAttentionCausal=9;

      // Indices into the integer parameters of a RoPE node
      PasLLMGraphRoPEPosition=0;
      PasLLMGraphRoPERotaryDim=1;
      PasLLMGraphRoPENonInterleaved=2;

      // Indices into the integer parameters of a sink rotation node
      PasLLMGraphRotateSinksCount=0;
      PasLLMGraphRotateSinksCountHeads=1;
      PasLLMGraphRotateSinksHeadDim=2;
      PasLLMGraphRotateSinksRotaryDim=3;
      PasLLMGraphRotateSinksNonInterleaved=4;

type EPasLLMGraph=class(Exception);

     TPasLLMGraphOperation=
      (
       None,            // Leaf: input, weight or external tensor
       View,            // Window into another tensor, no computation
       Fill,            // All elements set to the first float parameter
       GetRows,         // Rows of the F32 table in source 0 selected by the I32 token ids in source 1
       Quantize,        // Columns of the F32 source 0 converted into the data type of the result
       MatMul,          // Weight in source 0 times the quantized columns of source 1, F32 result
       MatMulExpert,    // Like MatMul, with the weight of each column taken from the expert list in source 0 by the selection in source 2
       Add,             // Source 0 plus source 1, which may be a single column added to every column; scaled by the first float parameter when the first integer parameter is 1
       AddExpertScaled, // Source 0 plus source 1 times the expert weight of the slot in the first integer parameter, taken from the selection in source 2
       Scale,           // Source 0 times the first float parameter
       Clip,            // Source 0 clamped to plus and minus the first float parameter
       RMSNorm,         // Each row of source 0 normalized, multiplied by source 1 when given, epsilon in the first float parameter
       RoPE,            // Rotary embedding of each row of source 0 at the position of its column
       Copy,            // Source 0 copied into the window source 1; the result is that window
       RotateSinks,     // The first rows of the key cache in source 0 rotated forward by one position, in place
       Attention,       // Source 0 queries, source 1 key cache, source 2 value cache
       GatedActivation, // Activation of source 0 times source 1, XIELU of source 1
       ExpertGate,      // Top-k selection with normalized weights from the gate logits in source 0
       Softcap          // tanh(source 0 / c) * c with c in the first float parameter
      );

     // Activation of the first operand of a gated activation; XIELU acts on the second operand alone
     TPasLLMGraphActivation=
      (
       SiLU,
       GELU,
       XIELU,
       ReLU,
       ReLU2,
       Swish,
       SoftPlus,
       Mish,
       Linear
      );

     TPasLLMGraphTensorRole=
      (
       Intermediate, // Lives in the buffer plan of the graph
       Input,        // Data set by the caller before each execution
       Weight,       // Data owned by a model
       External      // Data owned by the caller, persistent across executions
      );

     TPasLLMGraphDimensions=array[0..PasLLMGraphMaximumDimensions-1] of TPasLLMSizeInt;

     TPasLLMGraphIntegerParameters=array[0..PasLLMGraphMaximumIntegerParameters-1] of TPasLLMInt64;

     TPasLLMGraphFloatParameters=array[0..PasLLMGraphMaximumFloatParameters-1] of TPasLLMFloat;

     TPasLLMGraph=class;

     TPasLLMGraphTensor=class;

     TPasLLMGraphTensorSources=array[0..PasLLMGraphMaximumSources-1] of TPasLLMGraphTensor;

     { TPasLLMGraphTensor }
     TPasLLMGraphTensor=class
      private
       fGraph:TPasLLMGraph; // Graph this tensor belongs to
       fIndex:TPasLLMInt32; // Position in the node order of the graph
       fName:TPasLLMUTF8String; // Name for diagnostics
       fOperation:TPasLLMGraphOperation; // Operation that computes this tensor
       fRole:TPasLLMGraphTensorRole; // Where the data comes from
       fDataType:TPasLLMTensorDataType; // Data type of the elements
       fCounts:TPasLLMGraphDimensions; // Number of elements per dimension, innermost first
       fRowSize:TPasLLMSizeInt; // Bytes of one row of the innermost dimension
       fStrides:TPasLLMGraphDimensions; // Bytes between consecutive items of each dimension above the innermost one
       fSources:TPasLLMGraphTensorSources; // Operands
       fCountSources:TPasLLMInt32; // Number of operands
       fIntegerParameters:TPasLLMGraphIntegerParameters; // Integer parameters of the operation
       fFloatParameters:TPasLLMGraphFloatParameters; // Float parameters of the operation
       fViewOffset:TPasLLMSizeInt; // Byte offset of a view into its source
       fWeight:TPasLLMTensor; // Weight of a weight leaf
       fExperts:TPasLLMTensors; // Expert weights of a weight list leaf
       fData:Pointer; // Data, resolved by the executor for everything that is not a leaf
       fIsOutput:Boolean; // True if the data must stay valid until the end of the execution
       fStorage:TPasLLMGraphTensor; // Tensor owning the memory this tensor lives in, itself for allocated tensors
       fBufferOffset:TPasLLMSizeInt; // Offset in the buffer of the executor
       fBufferSize:TPasLLMSizeInt; // Bytes allocated in the buffer of the executor
       fLastUse:TPasLLMInt32; // Index of the last node that reads the storage of this tensor
       fBackendTag:TPasLLMInt32; // Backend chosen by the planner
       fLayerIndex:TPasLLMInt32;
       procedure Reset;
       function GetCount(const aIndex:TPasLLMInt32):TPasLLMSizeInt;
       function GetStride(const aIndex:TPasLLMInt32):TPasLLMSizeInt;
       function GetSource(const aIndex:TPasLLMInt32):TPasLLMGraphTensor;
       function GetIntegerParameter(const aIndex:TPasLLMInt32):TPasLLMInt64;
       procedure SetIntegerParameter(const aIndex:TPasLLMInt32;const aValue:TPasLLMInt64);
       function GetFloatParameter(const aIndex:TPasLLMInt32):TPasLLMFloat;
       procedure SetFloatParameter(const aIndex:TPasLLMInt32;const aValue:TPasLLMFloat);
      public
       constructor Create(const aGraph:TPasLLMGraph); reintroduce;
       destructor Destroy; override;
       function CountElements:TPasLLMSizeInt;
       function CountRows:TPasLLMSizeInt;
       function IsContiguous:Boolean;
       function DataSize:TPasLLMSizeInt;
       function RowPointer(const aRow1,aRow2,aRow3:TPasLLMSizeInt):Pointer;
       function RowPointerAt(const aRow:TPasLLMSizeInt):Pointer;
       procedure MarkAsOutput;
       procedure BindExternal(const aData:Pointer);
      public
       property Graph:TPasLLMGraph read fGraph;
       property Index:TPasLLMInt32 read fIndex;
       property Name:TPasLLMUTF8String read fName write fName;
       property Operation:TPasLLMGraphOperation read fOperation;
       property Role:TPasLLMGraphTensorRole read fRole;
       property DataType:TPasLLMTensorDataType read fDataType;
       property Counts[const aIndex:TPasLLMInt32]:TPasLLMSizeInt read GetCount;
       property RowSize:TPasLLMSizeInt read fRowSize;
       property Strides[const aIndex:TPasLLMInt32]:TPasLLMSizeInt read GetStride;
       property Sources[const aIndex:TPasLLMInt32]:TPasLLMGraphTensor read GetSource;
       property CountSources:TPasLLMInt32 read fCountSources;
       property IntegerParameters[const aIndex:TPasLLMInt32]:TPasLLMInt64 read GetIntegerParameter write SetIntegerParameter;
       property FloatParameters[const aIndex:TPasLLMInt32]:TPasLLMFloat read GetFloatParameter write SetFloatParameter;
       property ViewOffset:TPasLLMSizeInt read fViewOffset;
       property Weight:TPasLLMTensor read fWeight;
       property Experts:TPasLLMTensors read fExperts;
       property Data:Pointer read fData write fData;
       property IsOutput:Boolean read fIsOutput;
       property Storage:TPasLLMGraphTensor read fStorage write fStorage;
       property BufferOffset:TPasLLMSizeInt read fBufferOffset write fBufferOffset;
       property BufferSize:TPasLLMSizeInt read fBufferSize write fBufferSize;
       property LastUse:TPasLLMInt32 read fLastUse write fLastUse;
       property BackendTag:TPasLLMInt32 read fBackendTag write fBackendTag;
       property LayerIndex:TPasLLMInt32 read fLayerIndex;
     end;

     TPasLLMGraphTensors=array of TPasLLMGraphTensor;

     { TPasLLMGraph }
     TPasLLMGraph=class
      private
       fTensors:TPasLLMGraphTensors; // Node objects, reused across builds
       fCount:TPasLLMInt32; // Nodes in the current build
       fLayerIndex:TPasLLMInt32;
       fCountLayers:TPasLLMInt32;
       function GetTensor(const aIndex:TPasLLMInt32):TPasLLMGraphTensor;
       function NewTensor(const aOperation:TPasLLMGraphOperation;const aDataType:TPasLLMTensorDataType;const aCounts:array of TPasLLMSizeInt):TPasLLMGraphTensor;
       function NewUnary(const aOperation:TPasLLMGraphOperation;const aSource:TPasLLMGraphTensor):TPasLLMGraphTensor;
       procedure AddSource(const aTensor,aSource:TPasLLMGraphTensor);
      public
       constructor Create;
       destructor Destroy; override;
       class function RowBytes(const aDataType:TPasLLMTensorDataType;const aCount:TPasLLMSizeInt):TPasLLMSizeInt; static;
       procedure Clear;
       function Input(const aName:TPasLLMUTF8String;const aDataType:TPasLLMTensorDataType;const aCounts:array of TPasLLMSizeInt):TPasLLMGraphTensor;
       function External(const aName:TPasLLMUTF8String;const aDataType:TPasLLMTensorDataType;const aCounts:array of TPasLLMSizeInt;const aData:Pointer):TPasLLMGraphTensor;
       function WeightTensor(const aName:TPasLLMUTF8String;const aWeight:TPasLLMTensor;const aCountInputs,aCountOutputs:TPasLLMSizeInt):TPasLLMGraphTensor;
       function ExpertWeights(const aName:TPasLLMUTF8String;const aExperts:TPasLLMTensors;const aCountInputs,aCountOutputs:TPasLLMSizeInt):TPasLLMGraphTensor;
       function View(const aSource:TPasLLMGraphTensor;const aCounts:array of TPasLLMSizeInt;const aStrides:array of TPasLLMSizeInt;const aOffset:TPasLLMSizeInt):TPasLLMGraphTensor;
       function Fill(const aDataType:TPasLLMTensorDataType;const aCounts:array of TPasLLMSizeInt;const aValue:TPasLLMFloat):TPasLLMGraphTensor;
       function GetRows(const aTable,aTokens:TPasLLMGraphTensor):TPasLLMGraphTensor;
       function Quantize(const aSource:TPasLLMGraphTensor;const aDataType:TPasLLMTensorDataType):TPasLLMGraphTensor;
       function MatMul(const aWeight,aActivations:TPasLLMGraphTensor):TPasLLMGraphTensor;
       function MatMulExpert(const aExperts,aActivations,aSelection:TPasLLMGraphTensor;const aSlot:TPasLLMInt32):TPasLLMGraphTensor;
       function Add(const aA,aB:TPasLLMGraphTensor):TPasLLMGraphTensor;
       function AddScaled(const aA,aB:TPasLLMGraphTensor;const aScale:TPasLLMFloat):TPasLLMGraphTensor;
       function AddExpertScaled(const aA,aB,aSelection:TPasLLMGraphTensor;const aSlot:TPasLLMInt32):TPasLLMGraphTensor;
       function Scale(const aSource:TPasLLMGraphTensor;const aFactor:TPasLLMFloat):TPasLLMGraphTensor;
       function Clip(const aSource:TPasLLMGraphTensor;const aLimit:TPasLLMFloat):TPasLLMGraphTensor;
       function RMSNorm(const aSource,aWeights:TPasLLMGraphTensor;const aEpsilon:TPasLLMFloat):TPasLLMGraphTensor;
       function RoPE(const aSource:TPasLLMGraphTensor;const aPosition:TPasLLMInt64;const aTheta:TPasLLMFloat;const aRotaryDim:TPasLLMInt32;const aNonInterleaved:Boolean):TPasLLMGraphTensor;
       function Copy(const aSource,aDestination:TPasLLMGraphTensor):TPasLLMGraphTensor;
       function RotateSinks(const aKeyCache:TPasLLMGraphTensor;const aCountSinks,aCountHeads,aHeadDim,aRotaryDim:TPasLLMInt32;const aTheta:TPasLLMFloat;const aNonInterleaved:Boolean):TPasLLMGraphTensor;
       function Attention(const aQueries,aKeyCache,aValueCache:TPasLLMGraphTensor;const aHeadDim,aCountQueryHeads,aCountKeyValueHeads:TPasLLMInt32;const aPosition:TPasLLMInt64;const aMaximumSequenceLength:TPasLLMInt32;const aAttentionType:TPasLLMAttentionType;const aSWAType:TPasLLMSWAType;const aSlidingWindow,aChunkSize:TPasLLMInt32;const aSoftcapping:TPasLLMFloat;const aCausal:Boolean=true):TPasLLMGraphTensor;
       function GatedActivation(const aA,aB:TPasLLMGraphTensor;const aActivation:TPasLLMGraphActivation;const aAlphaP,aAlphaN,aBeta,aEpsilon:TPasLLMFloat):TPasLLMGraphTensor;
       function ExpertGate(const aLogits:TPasLLMGraphTensor;const aCountActive:TPasLLMInt32):TPasLLMGraphTensor;
       function Softcap(const aSource:TPasLLMGraphTensor;const aCap:TPasLLMFloat):TPasLLMGraphTensor;
      public
       property Count:TPasLLMInt32 read fCount;
       property LayerIndex:TPasLLMInt32 read fLayerIndex write fLayerIndex;
       property CountLayers:TPasLLMInt32 read fCountLayers write fCountLayers;
       property Tensors[const aIndex:TPasLLMInt32]:TPasLLMGraphTensor read GetTensor; default;
     end;

implementation

{ TPasLLMGraphTensor }

constructor TPasLLMGraphTensor.Create(const aGraph:TPasLLMGraph);
begin
 inherited Create;
 fGraph:=aGraph;
 fExperts:=nil;
 Reset;
end;

destructor TPasLLMGraphTensor.Destroy;
begin
 fExperts:=nil;
 inherited Destroy;
end;

procedure TPasLLMGraphTensor.Reset;
var Index:TPasLLMInt32;
begin
 fIndex:=-1;
 fName:='';
 fOperation:=TPasLLMGraphOperation.None;
 fRole:=TPasLLMGraphTensorRole.Intermediate;
 fDataType:=TPasLLMTensorDataType.F32;
 for Index:=0 to PasLLMGraphMaximumDimensions-1 do begin
  fCounts[Index]:=1;
  fStrides[Index]:=0;
 end;
 fRowSize:=0;
 for Index:=0 to PasLLMGraphMaximumSources-1 do begin
  fSources[Index]:=nil;
 end;
 fCountSources:=0;
 for Index:=0 to PasLLMGraphMaximumIntegerParameters-1 do begin
  fIntegerParameters[Index]:=0;
 end;

 // Clear the floating-point operation parameters.
 for Index:=0 to PasLLMGraphMaximumFloatParameters-1 do begin
  fFloatParameters[Index]:=0.0;
 end;
 fViewOffset:=0;
 fWeight:=nil;
 fExperts:=nil;
 fData:=nil;
 fIsOutput:=false;
 fStorage:=nil;
 fBufferOffset:=0;
 fBufferSize:=0;
 fLastUse:=-1;
 fBackendTag:=0;
end;

function TPasLLMGraphTensor.GetCount(const aIndex:TPasLLMInt32):TPasLLMSizeInt;
begin
 result:=fCounts[aIndex];
end;

function TPasLLMGraphTensor.GetStride(const aIndex:TPasLLMInt32):TPasLLMSizeInt;
begin
 result:=fStrides[aIndex];
end;

function TPasLLMGraphTensor.GetSource(const aIndex:TPasLLMInt32):TPasLLMGraphTensor;
begin
 result:=fSources[aIndex];
end;

function TPasLLMGraphTensor.GetIntegerParameter(const aIndex:TPasLLMInt32):TPasLLMInt64;
begin
 result:=fIntegerParameters[aIndex];
end;

procedure TPasLLMGraphTensor.SetIntegerParameter(const aIndex:TPasLLMInt32;const aValue:TPasLLMInt64);
begin
 fIntegerParameters[aIndex]:=aValue;
end;

function TPasLLMGraphTensor.GetFloatParameter(const aIndex:TPasLLMInt32):TPasLLMFloat;
begin
 result:=fFloatParameters[aIndex];
end;

procedure TPasLLMGraphTensor.SetFloatParameter(const aIndex:TPasLLMInt32;const aValue:TPasLLMFloat);
begin
 fFloatParameters[aIndex]:=aValue;
end;

function TPasLLMGraphTensor.CountElements:TPasLLMSizeInt;
begin
 result:=((fCounts[0]*fCounts[1])*fCounts[2])*fCounts[3];
end;

function TPasLLMGraphTensor.CountRows:TPasLLMSizeInt;
begin
 result:=(fCounts[1]*fCounts[2])*fCounts[3];
end;

function TPasLLMGraphTensor.IsContiguous:Boolean;
begin
 result:=(fStrides[1]=fRowSize) and
         (fStrides[2]=(fStrides[1]*fCounts[1])) and
         (fStrides[3]=(fStrides[2]*fCounts[2]));
end;

function TPasLLMGraphTensor.DataSize:TPasLLMSizeInt;
begin
 result:=fRowSize*CountRows;
end;

function TPasLLMGraphTensor.RowPointer(const aRow1,aRow2,aRow3:TPasLLMSizeInt):Pointer;
begin
 result:=@PPasLLMUInt8Array(fData)^[((aRow1*fStrides[1])+(aRow2*fStrides[2]))+(aRow3*fStrides[3])];
end;

// Row by linear index over the dimensions above the innermost one
function TPasLLMGraphTensor.RowPointerAt(const aRow:TPasLLMSizeInt):Pointer;
var Row1,Row2,Row3:TPasLLMSizeInt;
begin
 Row1:=aRow mod fCounts[1];
 Row2:=(aRow div fCounts[1]) mod fCounts[2];
 Row3:=aRow div (fCounts[1]*fCounts[2]);
 result:=RowPointer(Row1,Row2,Row3);
end;

procedure TPasLLMGraphTensor.MarkAsOutput;
begin
 fIsOutput:=true;
end;

// Lets a computed node write directly into memory of the caller instead of the buffer of the executor
procedure TPasLLMGraphTensor.BindExternal(const aData:Pointer);
begin
 fRole:=TPasLLMGraphTensorRole.External;
 fData:=aData;
 fIsOutput:=true;
end;

{ TPasLLMGraph }

constructor TPasLLMGraph.Create;
begin
 inherited Create;
 fLayerIndex:=-1;
 fTensors:=nil;
 fCount:=0;
end;

destructor TPasLLMGraph.Destroy;
var Index:TPasLLMInt32;
begin
 for Index:=0 to length(fTensors)-1 do begin
  FreeAndNil(fTensors[Index]);
 end;
 fTensors:=nil;
 inherited Destroy;
end;

class function TPasLLMGraph.RowBytes(const aDataType:TPasLLMTensorDataType;const aCount:TPasLLMSizeInt):TPasLLMSizeInt;
var DataTypeData:PPasLLMDataTypeData;
begin
 DataTypeData:=@PasLLMTensorDataTypes[aDataType];
 if DataTypeData^.GroupSize>1 then begin
  result:=((aCount+(DataTypeData^.GroupSize-1)) div DataTypeData^.GroupSize)*DataTypeData^.GroupBytes;
 end else begin
  result:=aCount*DataTypeData^.GroupBytes;
 end;
end;

function TPasLLMGraph.GetTensor(const aIndex:TPasLLMInt32):TPasLLMGraphTensor;
begin
 result:=fTensors[aIndex];
end;

procedure TPasLLMGraph.Clear;
begin
 fCount:=0;
 fLayerIndex:=-1;
 fCountLayers:=0;
end;

function TPasLLMGraph.NewTensor(const aOperation:TPasLLMGraphOperation;const aDataType:TPasLLMTensorDataType;const aCounts:array of TPasLLMSizeInt):TPasLLMGraphTensor;
var Index:TPasLLMInt32;
begin

 // Reuse a node object of an earlier build where possible
 if fCount>=length(fTensors) then begin
  SetLength(fTensors,(fCount*2)+64);
  for Index:=fCount to length(fTensors)-1 do begin
   fTensors[Index]:=nil;
  end;
 end;
 result:=fTensors[fCount];
 if assigned(result) then begin
  result.Reset;
 end else begin
  result:=TPasLLMGraphTensor.Create(self);
  fTensors[fCount]:=result;
 end;
 result.fIndex:=fCount;
 result.fLayerIndex:=fLayerIndex;
 inc(fCount);

 // Shape and contiguous strides
 result.fOperation:=aOperation;
 result.fDataType:=aDataType;
 if length(aCounts)>PasLLMGraphMaximumDimensions then begin
  raise EPasLLMGraph.Create('Too many dimensions');
 end;

 // Initialize the extents and derive the contiguous row layout.
 for Index:=0 to length(aCounts)-1 do begin
  result.fCounts[Index]:=aCounts[Index];
 end;
 result.fRowSize:=RowBytes(aDataType,result.fCounts[0]);
 result.fStrides[0]:=PasLLMTensorDataTypes[aDataType].Size;
 result.fStrides[1]:=result.fRowSize;
 result.fStrides[2]:=result.fStrides[1]*result.fCounts[1];
 result.fStrides[3]:=result.fStrides[2]*result.fCounts[2];

end;

function TPasLLMGraph.NewUnary(const aOperation:TPasLLMGraphOperation;const aSource:TPasLLMGraphTensor):TPasLLMGraphTensor;
begin
 result:=NewTensor(aOperation,aSource.fDataType,[aSource.fCounts[0],aSource.fCounts[1],aSource.fCounts[2],aSource.fCounts[3]]);
 AddSource(result,aSource);
end;

procedure TPasLLMGraph.AddSource(const aTensor,aSource:TPasLLMGraphTensor);
begin
 if aTensor.fCountSources>=PasLLMGraphMaximumSources then begin
  raise EPasLLMGraph.Create('Too many sources');
 end;
 if assigned(aSource) and (aSource.fGraph<>self) then begin
  raise EPasLLMGraph.Create('Source belongs to another graph');
 end;
 aTensor.fSources[aTensor.fCountSources]:=aSource;
 inc(aTensor.fCountSources);
end;

function TPasLLMGraph.Input(const aName:TPasLLMUTF8String;const aDataType:TPasLLMTensorDataType;const aCounts:array of TPasLLMSizeInt):TPasLLMGraphTensor;
begin
 result:=NewTensor(TPasLLMGraphOperation.None,aDataType,aCounts);
 result.fRole:=TPasLLMGraphTensorRole.Input;
 result.fName:=aName;
end;

function TPasLLMGraph.External(const aName:TPasLLMUTF8String;const aDataType:TPasLLMTensorDataType;const aCounts:array of TPasLLMSizeInt;const aData:Pointer):TPasLLMGraphTensor;
begin
 result:=NewTensor(TPasLLMGraphOperation.None,aDataType,aCounts);
 result.fRole:=TPasLLMGraphTensorRole.External;
 result.fName:=aName;
 result.fData:=aData;
end;

function TPasLLMGraph.WeightTensor(const aName:TPasLLMUTF8String;const aWeight:TPasLLMTensor;const aCountInputs,aCountOutputs:TPasLLMSizeInt):TPasLLMGraphTensor;
begin
 result:=NewTensor(TPasLLMGraphOperation.None,aWeight.DataType,[aCountInputs,aCountOutputs]);
 result.fRole:=TPasLLMGraphTensorRole.Weight;
 result.fName:=aName;
 result.fWeight:=aWeight;
 result.fData:=aWeight.Values;
end;

function TPasLLMGraph.ExpertWeights(const aName:TPasLLMUTF8String;const aExperts:TPasLLMTensors;const aCountInputs,aCountOutputs:TPasLLMSizeInt):TPasLLMGraphTensor;
begin
 if length(aExperts)=0 then begin
  raise EPasLLMGraph.Create('Empty expert list "'+aName+'"');
 end;
 result:=NewTensor(TPasLLMGraphOperation.None,aExperts[0].DataType,[aCountInputs,aCountOutputs,length(aExperts)]);
 result.fRole:=TPasLLMGraphTensorRole.Weight;
 result.fName:=aName;
 result.fExperts:=aExperts;
end;

function TPasLLMGraph.View(const aSource:TPasLLMGraphTensor;const aCounts:array of TPasLLMSizeInt;const aStrides:array of TPasLLMSizeInt;const aOffset:TPasLLMSizeInt):TPasLLMGraphTensor;
var Index:TPasLLMInt32;
begin
 result:=NewTensor(TPasLLMGraphOperation.View,aSource.fDataType,aCounts);
 AddSource(result,aSource);
 for Index:=0 to length(aStrides)-1 do begin
  result.fStrides[Index+1]:=aStrides[Index];
 end;
 result.fViewOffset:=aOffset;
end;

function TPasLLMGraph.Fill(const aDataType:TPasLLMTensorDataType;const aCounts:array of TPasLLMSizeInt;const aValue:TPasLLMFloat):TPasLLMGraphTensor;
begin
 result:=NewTensor(TPasLLMGraphOperation.Fill,aDataType,aCounts);
 result.fFloatParameters[0]:=aValue;
end;

function TPasLLMGraph.GetRows(const aTable,aTokens:TPasLLMGraphTensor):TPasLLMGraphTensor;
begin
 result:=NewTensor(TPasLLMGraphOperation.GetRows,aTable.fDataType,[aTable.fCounts[0],aTokens.fCounts[0]]);
 AddSource(result,aTable);
 AddSource(result,aTokens);
end;

function TPasLLMGraph.Quantize(const aSource:TPasLLMGraphTensor;const aDataType:TPasLLMTensorDataType):TPasLLMGraphTensor;
begin
 result:=NewTensor(TPasLLMGraphOperation.Quantize,aDataType,[aSource.fCounts[0],aSource.fCounts[1],aSource.fCounts[2],aSource.fCounts[3]]);
 AddSource(result,aSource);
end;

function TPasLLMGraph.MatMul(const aWeight,aActivations:TPasLLMGraphTensor):TPasLLMGraphTensor;
begin
 if aWeight.fCounts[0]<>aActivations.fCounts[0] then begin
  raise EPasLLMGraph.Create('MatMul input size mismatch for "'+aWeight.fName+'"');
 end;
 result:=NewTensor(TPasLLMGraphOperation.MatMul,TPasLLMTensorDataType.F32,[aWeight.fCounts[1],aActivations.fCounts[1]]);
 AddSource(result,aWeight);
 AddSource(result,aActivations);
end;

function TPasLLMGraph.MatMulExpert(const aExperts,aActivations,aSelection:TPasLLMGraphTensor;const aSlot:TPasLLMInt32):TPasLLMGraphTensor;
begin
 if aExperts.fCounts[0]<>aActivations.fCounts[0] then begin
  raise EPasLLMGraph.Create('Expert MatMul input size mismatch for "'+aExperts.fName+'"');
 end;
 result:=NewTensor(TPasLLMGraphOperation.MatMulExpert,TPasLLMTensorDataType.F32,[aExperts.fCounts[1],aActivations.fCounts[1]]);
 AddSource(result,aExperts);
 AddSource(result,aActivations);
 AddSource(result,aSelection);
 result.fIntegerParameters[0]:=aSlot;
end;

function TPasLLMGraph.Add(const aA,aB:TPasLLMGraphTensor):TPasLLMGraphTensor;
begin
 result:=NewUnary(TPasLLMGraphOperation.Add,aA);
 AddSource(result,aB);
 result.fIntegerParameters[0]:=0;
end;

function TPasLLMGraph.AddScaled(const aA,aB:TPasLLMGraphTensor;const aScale:TPasLLMFloat):TPasLLMGraphTensor;
begin
 result:=NewUnary(TPasLLMGraphOperation.Add,aA);
 AddSource(result,aB);
 result.fIntegerParameters[0]:=1;
 result.fFloatParameters[0]:=aScale;
end;

function TPasLLMGraph.AddExpertScaled(const aA,aB,aSelection:TPasLLMGraphTensor;const aSlot:TPasLLMInt32):TPasLLMGraphTensor;
begin
 result:=NewUnary(TPasLLMGraphOperation.AddExpertScaled,aA);
 AddSource(result,aB);
 AddSource(result,aSelection);
 result.fIntegerParameters[0]:=aSlot;
end;

function TPasLLMGraph.Scale(const aSource:TPasLLMGraphTensor;const aFactor:TPasLLMFloat):TPasLLMGraphTensor;
begin
 result:=NewUnary(TPasLLMGraphOperation.Scale,aSource);
 result.fFloatParameters[0]:=aFactor;
end;

function TPasLLMGraph.Clip(const aSource:TPasLLMGraphTensor;const aLimit:TPasLLMFloat):TPasLLMGraphTensor;
begin
 result:=NewUnary(TPasLLMGraphOperation.Clip,aSource);
 result.fFloatParameters[0]:=aLimit;
end;

function TPasLLMGraph.RMSNorm(const aSource,aWeights:TPasLLMGraphTensor;const aEpsilon:TPasLLMFloat):TPasLLMGraphTensor;
begin
 result:=NewUnary(TPasLLMGraphOperation.RMSNorm,aSource);
 AddSource(result,aWeights);
 result.fFloatParameters[0]:=aEpsilon;
end;

function TPasLLMGraph.RoPE(const aSource:TPasLLMGraphTensor;const aPosition:TPasLLMInt64;const aTheta:TPasLLMFloat;const aRotaryDim:TPasLLMInt32;const aNonInterleaved:Boolean):TPasLLMGraphTensor;
begin
 result:=NewUnary(TPasLLMGraphOperation.RoPE,aSource);
 result.fIntegerParameters[PasLLMGraphRoPEPosition]:=aPosition;
 result.fIntegerParameters[PasLLMGraphRoPERotaryDim]:=aRotaryDim;
 result.fIntegerParameters[PasLLMGraphRoPENonInterleaved]:=ord(aNonInterleaved);
 result.fFloatParameters[0]:=aTheta;
end;

function TPasLLMGraph.Copy(const aSource,aDestination:TPasLLMGraphTensor):TPasLLMGraphTensor;
begin
 if aSource.CountElements<>aDestination.CountElements then begin
  raise EPasLLMGraph.Create('Copy size mismatch');
 end;
 result:=NewTensor(TPasLLMGraphOperation.Copy,aDestination.fDataType,[aDestination.fCounts[0],aDestination.fCounts[1],aDestination.fCounts[2],aDestination.fCounts[3]]);
 result.fStrides:=aDestination.fStrides;
 AddSource(result,aSource);
 AddSource(result,aDestination);
end;

function TPasLLMGraph.RotateSinks(const aKeyCache:TPasLLMGraphTensor;const aCountSinks,aCountHeads,aHeadDim,aRotaryDim:TPasLLMInt32;const aTheta:TPasLLMFloat;const aNonInterleaved:Boolean):TPasLLMGraphTensor;
begin
 result:=NewTensor(TPasLLMGraphOperation.RotateSinks,aKeyCache.fDataType,[aKeyCache.fCounts[0],aKeyCache.fCounts[1],aKeyCache.fCounts[2],aKeyCache.fCounts[3]]);
 result.fStrides:=aKeyCache.fStrides;
 AddSource(result,aKeyCache);
 result.fIntegerParameters[PasLLMGraphRotateSinksCount]:=aCountSinks;
 result.fIntegerParameters[PasLLMGraphRotateSinksCountHeads]:=aCountHeads;
 result.fIntegerParameters[PasLLMGraphRotateSinksHeadDim]:=aHeadDim;
 result.fIntegerParameters[PasLLMGraphRotateSinksRotaryDim]:=aRotaryDim;
 result.fIntegerParameters[PasLLMGraphRotateSinksNonInterleaved]:=ord(aNonInterleaved);
 result.fFloatParameters[0]:=aTheta;
end;

function TPasLLMGraph.Attention(const aQueries,aKeyCache,aValueCache:TPasLLMGraphTensor;const aHeadDim,aCountQueryHeads,aCountKeyValueHeads:TPasLLMInt32;const aPosition:TPasLLMInt64;const aMaximumSequenceLength:TPasLLMInt32;const aAttentionType:TPasLLMAttentionType;const aSWAType:TPasLLMSWAType;const aSlidingWindow,aChunkSize:TPasLLMInt32;const aSoftcapping:TPasLLMFloat;const aCausal:Boolean):TPasLLMGraphTensor;
begin
 result:=NewTensor(TPasLLMGraphOperation.Attention,TPasLLMTensorDataType.F32,[aHeadDim*aCountQueryHeads,aQueries.CountElements div (aHeadDim*aCountQueryHeads)]);
 AddSource(result,aQueries);
 AddSource(result,aKeyCache);
 AddSource(result,aValueCache);
 result.fIntegerParameters[PasLLMGraphAttentionHeadDim]:=aHeadDim;
 result.fIntegerParameters[PasLLMGraphAttentionCountQueryHeads]:=aCountQueryHeads;
 result.fIntegerParameters[PasLLMGraphAttentionCountKeyValueHeads]:=aCountKeyValueHeads;
 result.fIntegerParameters[PasLLMGraphAttentionPosition]:=aPosition;
 result.fIntegerParameters[PasLLMGraphAttentionMaximumSequenceLength]:=aMaximumSequenceLength;
 result.fIntegerParameters[PasLLMGraphAttentionType]:=ord(aAttentionType);
 result.fIntegerParameters[PasLLMGraphAttentionSWAType]:=ord(aSWAType);
 result.fIntegerParameters[PasLLMGraphAttentionSlidingWindow]:=aSlidingWindow;
 result.fIntegerParameters[PasLLMGraphAttentionChunkSize]:=aChunkSize;
 result.fIntegerParameters[PasLLMGraphAttentionCausal]:=ord(aCausal);
 result.fFloatParameters[0]:=aSoftcapping;
end;

function TPasLLMGraph.GatedActivation(const aA,aB:TPasLLMGraphTensor;const aActivation:TPasLLMGraphActivation;const aAlphaP,aAlphaN,aBeta,aEpsilon:TPasLLMFloat):TPasLLMGraphTensor;
begin
 result:=NewUnary(TPasLLMGraphOperation.GatedActivation,aB);
 result.fSources[0]:=aA;
 AddSource(result,aB);
 result.fIntegerParameters[0]:=ord(aActivation);
 result.fFloatParameters[0]:=aAlphaP;
 result.fFloatParameters[1]:=aAlphaN;
 result.fFloatParameters[2]:=aBeta;
 result.fFloatParameters[3]:=aEpsilon;
end;

function TPasLLMGraph.ExpertGate(const aLogits:TPasLLMGraphTensor;const aCountActive:TPasLLMInt32):TPasLLMGraphTensor;
begin
 result:=NewTensor(TPasLLMGraphOperation.ExpertGate,TPasLLMTensorDataType.F32,[2,aCountActive,aLogits.fCounts[1]]);
 AddSource(result,aLogits);
 result.fIntegerParameters[0]:=aCountActive;
end;

function TPasLLMGraph.Softcap(const aSource:TPasLLMGraphTensor;const aCap:TPasLLMFloat):TPasLLMGraphTensor;
begin
 result:=NewUnary(TPasLLMGraphOperation.Softcap,aSource);
 result.fFloatParameters[0]:=aCap;
end;

end.
