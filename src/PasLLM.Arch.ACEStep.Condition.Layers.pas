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
unit PasLLM.Arch.ACEStep.Condition.Layers;
{$i PasLLM.inc}

interface

uses SysUtils,PasMP,PasLLM.Types,PasLLM.Tensor;

type TPasLLMCondTensor=record
      Values:TPasLLMFloatDynamicArray;
      Buffer:TObject;
      Rows:TPasLLMInt32;
      Width:TPasLLMInt32;
     end;

     // CPU operations over row-major conditioning tensors.
     { TPasLLMCondLayers }
     TPasLLMCondLayers=class
      private
       fPool:TPasMP;
       procedure ProjectRows(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;
                             const aFromIndex,aToIndex:TPasMPNativeInt);
       function Product(const aInput,aWeight:TPasLLMCondTensor;const aPacked:TPasLLMTensor):TPasLLMCondTensor;
      public
       constructor Create(const aPool:TPasMP=nil);
       destructor Destroy; override;
       property Pool:TPasMP read fPool;
       procedure BeginLayer; virtual;
       procedure EndLayer; virtual;
       function Load(const aData:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32):TPasLLMCondTensor; virtual;
       function Read(const aTensor:TPasLLMCondTensor):TPasLLMFloatDynamicArray; virtual;
       function Project(const aInput,aWeight:TPasLLMCondTensor):TPasLLMCondTensor; virtual;
       function ProjectPacked(const aInput:TPasLLMCondTensor;const aWeight:TPasLLMTensor;const aOwner:TObject):TPasLLMCondTensor; virtual;
       function DeviceMemoryBytes:TPasLLMUInt64; virtual;
       procedure ReleasePacked(const aOwner:TObject); virtual;
       function Norm(const aInput,aWeight:TPasLLMCondTensor):TPasLLMCondTensor; virtual;
       function Rotate(const aInput,aTable:TPasLLMCondTensor):TPasLLMCondTensor; virtual;
       function Attend(const aQ,aK,aV:TPasLLMCondTensor;const aMask:TPasLLMInt32DynamicArray;
                       const aCausal:boolean;const aRadius:TPasLLMInt32;const aWindow:TPasLLMInt32=0;const aBatch:TPasLLMInt32=1;
                       const aZeroMasked:boolean=false;const aProbabilities:PPasLLMFloatDynamicArray=nil):TPasLLMCondTensor; virtual;
       function ScaleAdd(const aInput,aScale,aAddend:TPasLLMCondTensor;const aUnitScale:boolean):TPasLLMCondTensor; virtual;
       function Combine(const aLeft,aRight:TPasLLMCondTensor;const aGate:boolean):TPasLLMCondTensor; virtual;
     end;

// Channel widths and dimensions used by the conditioning attention layers.
const PasLLMCondHeadDim=128;
      PasLLMCondEpsilon:TPasLLMFloat=1e-6;

function CondCount(const aRows,aWidth:TPasLLMInt32):TPasLLMSizeInt;
procedure CondAttentionRows(const aQ,aK,aV:TPasLLMCondTensor;const aBatch,aWindow,aMaskSize:TPasLLMInt32;out aRows,aKeys:TPasLLMInt32);

implementation

uses Math,PasLLM.Backend.CPU,PasLLM.Arch.HTDemucs.Matrix;

// Rows processed together by a projection worker.
const ProjectionBlock=64;

type TPasLLMCondProduct=record
      Input:TPasLLMCondTensor;
      Weight:TPasLLMCondTensor;
      PackedWeights:TPasLLMTensor;
      Output:TPasLLMCondTensor;
     end;
     PPasLLMCondProduct=^TPasLLMCondProduct;

// Check the row and channel dimensions and return their product.
function CondCount(const aRows,aWidth:TPasLLMInt32):TPasLLMSizeInt;
begin
 if ((aRows<=0) or (aWidth<=0)) or ((TPasLLMInt64(aRows)*aWidth)>(High(TPasLLMSizeInt) div SizeOf(TPasLLMFloat))) then begin
  raise EArgumentException.Create('Invalid conditioning tensor dimensions');
 end;
 result:=TPasLLMSizeInt(aRows)*aWidth;
end;

function AllocateTensor(const aRows,aWidth:TPasLLMInt32):TPasLLMCondTensor;
begin
 result:=Default(TPasLLMCondTensor);
 SetLength(result.Values,CondCount(aRows,aWidth));
 result.Rows:=aRows;
 result.Width:=aWidth;
end;

{ TPasLLMCondLayers }

constructor TPasLLMCondLayers.Create(const aPool:TPasMP);
begin
 inherited Create;
 {$if not (defined(fpc) and defined(cpui386) and defined(linux))}
 fPool:=aPool;
 {$ifend}
end;

destructor TPasLLMCondLayers.Destroy;
begin
 inherited Destroy;
end;

procedure TPasLLMCondLayers.BeginLayer;
begin
end;

procedure TPasLLMCondLayers.EndLayer;
begin
end;

// Construct a tensor from the supplied data and dimensions.
function TPasLLMCondLayers.Load(const aData:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32):TPasLLMCondTensor;
begin
 result:=Default(TPasLLMCondTensor);
 if (((aWidth<=0) or (length(aData)=0)) or ((length(aData) mod aWidth)<>0)) or
    ((TPasLLMInt64(length(aData)) div aWidth)>High(TPasLLMInt32)) then begin
  raise EArgumentException.Create('Invalid conditioning input width');
 end;
 result.Rows:=length(aData) div aWidth;
 result.Width:=aWidth;
 result.Values:=aData;
end;

function TPasLLMCondLayers.Read(const aTensor:TPasLLMCondTensor):TPasLLMFloatDynamicArray;
begin
 result:=aTensor.Values;
end;

{$ifdef cpuamd64}
// Accumulate both guidance rows while unpacking eight adjacent BF16 weights per load.
procedure PackedPairAVX2(const aWeights:PPasLLMUInt16Array;const aInputs,aSums:PPasLLMFloatArray;
                         const aWidth:TPasLLMSizeInt); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
 {$ifndef fpc}
 .noframe
 {$endif}
 lea r10,[rdx+r9*4]
 vxorps ymm0,ymm0,ymm0
 vxorps ymm1,ymm1,ymm1

@Loop:
 vpmovzxwd ymm2,xmmword ptr [rcx]
 vpslld ymm2,ymm2,16
 vfmadd231ps ymm0,ymm2,ymmword ptr [rdx]
 vfmadd231ps ymm1,ymm2,ymmword ptr [r10]
 add rcx,16
 add rdx,32
 add r10,32
 sub r9,8
 jnz @Loop

 vextractf128 xmm2,ymm0,1
 vextractf128 xmm3,ymm1,1
 vaddps xmm0,xmm0,xmm2
 vaddps xmm1,xmm1,xmm3
 vhaddps xmm0,xmm0,xmm1
 vhaddps xmm0,xmm0,xmm0
 vmovlps qword ptr [r8],xmm0
 vzeroupper
end;
{$endif}

// Multiply each input row by the projection weights.
procedure TPasLLMCondLayers.ProjectRows(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;
                                        const aFromIndex,aToIndex:TPasMPNativeInt);
var Product:PPasLLMCondProduct;
    Block,Column,Columns,Row,Index:TPasLLMSizeInt;
    Words:PPasLLMUInt16Array;
    Bits:TPasLLMUInt32;
    Sum,Second:TPasLLMFloat;
{$ifdef cpuamd64}
    Sums:array[0..1] of TPasLLMFloat;
    UsePairKernel:boolean;
{$endif}
begin

 Product:=aData;

 if assigned(Product^.PackedWeights) then begin

  {$ifdef cpuamd64}
  UsePairKernel:=((Product^.Input.Rows=2) and ((Product^.Weight.Width and 7)=0)) and
                 ((PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask))=
                  (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask));
  {$endif}

  // Both guidance branches can share one pass over the packed row.
  for Row:=aFromIndex*ProjectionBlock to min((aToIndex+1)*ProjectionBlock,Product^.Weight.Rows)-1 do begin

   Words:=@PPasLLMUInt16Array(Product^.PackedWeights.Values)^[Row*Product^.Weight.Width];

   {$ifdef cpuamd64}
   if UsePairKernel then begin
    PackedPairAVX2(Words,Pointer(Product^.Input.Values),@Sums,Product^.Weight.Width);
    Product^.Output.Values[Row]:=Sums[0];
    Product^.Output.Values[Product^.Output.Width+Row]:=Sums[1];
    continue;
   end;
   {$endif}

   Sum:=0;

   if Product^.Input.Rows=2 then begin

    Second:=0;

    for Index:=0 to Product^.Weight.Width-1 do begin
     Bits:=TPasLLMUInt32(Words^[Index]) shl 16;
     Sum:=Sum+(PPasLLMFloat(@Bits)^*Product^.Input.Values[Index]);
     Second:=Second+(PPasLLMFloat(@Bits)^*Product^.Input.Values[Product^.Input.Width+Index]);
    end;

    Product^.Output.Values[Product^.Output.Width+Row]:=Second;

   end else begin
    for Index:=0 to Product^.Weight.Width-1 do begin
     Bits:=TPasLLMUInt32(Words^[Index]) shl 16;
     Sum:=Sum+(PPasLLMFloat(@Bits)^*Product^.Input.Values[Index]);
    end;
   end;

   Product^.Output.Values[Row]:=Sum;

  end;

  exit;

 end;

 // Multi-row projections use the packed matrix panels of the general multiplication kernel.
 for Block:=aFromIndex to aToIndex do begin
  Column:=Block*ProjectionBlock;
  Columns:=min(ProjectionBlock,Product^.Weight.Rows-Column);
  HTDemucsMultiply(Product^.Input.Rows,Columns,Product^.Input.Width,@Product^.Input.Values[0],Product^.Input.Width,
                   @Product^.Weight.Values[Column*Product^.Weight.Width],Product^.Weight.Width,
                   @Product^.Output.Values[Column],Product^.Output.Width,false,true);
 end;

end;

function TPasLLMCondLayers.DeviceMemoryBytes:TPasLLMUInt64;
begin
 result:=0;
end;

procedure TPasLLMCondLayers.ReleasePacked(const aOwner:TObject);
begin
end;

// Project rows with the weight matrix in its packed representation.
function TPasLLMCondLayers.ProjectPacked(const aInput:TPasLLMCondTensor;const aWeight:TPasLLMTensor;const aOwner:TObject):TPasLLMCondTensor;
var Expanded:TPasLLMCondTensor;
begin

 if (aInput.Rows<=2) and (aWeight.DataType=TPasLLMTensorDataType.BF16) then begin
  Expanded:=Default(TPasLLMCondTensor);
  Expanded.Width:=aInput.Width;
  Expanded.Rows:=aWeight.Size div aInput.Width;
  result:=Product(aInput,Expanded,aWeight);
  exit;
 end;

 Expanded:=AllocateTensor(aWeight.Size div aInput.Width,aInput.Width);
 aWeight.Dequantize(Pointer(Expanded.Values),aWeight.Size);
 result:=Project(aInput,Expanded);

end;

function TPasLLMCondLayers.Project(const aInput,aWeight:TPasLLMCondTensor):TPasLLMCondTensor;
begin
 result:=Product(aInput,aWeight,nil);
end;

// Compute the matrix product for the assigned output rows.
function TPasLLMCondLayers.Product(const aInput,aWeight:TPasLLMCondTensor;const aPacked:TPasLLMTensor):TPasLLMCondTensor;
var Job:TPasLLMCondProduct;
    Blocks,Granularity:TPasLLMInt32;
begin

 result:=AllocateTensor(aInput.Rows,aWeight.Rows);
 Job.Input:=aInput;
 Job.Weight:=aWeight;
 Job.PackedWeights:=aPacked;
 Job.Output:=result;
 Blocks:=((aWeight.Rows-1) div ProjectionBlock)+1;

 if assigned(fPool) and (Blocks>1) then begin
  Granularity:=max(1,Blocks div max(1,fPool.CountJobWorkerThreads));
  fPool.Invoke(fPool.ParallelFor(@Job,0,Blocks-1,ProjectRows,Granularity,PasMPDefaultDepth,nil,0,0,0,false));
 end else begin
  ProjectRows(nil,0,@Job,0,Blocks-1);
 end;

end;

// Normalize tensor features along the layer's channel dimension.
function TPasLLMCondLayers.Norm(const aInput,aWeight:TPasLLMCondTensor):TPasLLMCondTensor;
var Row,Width,Column:TPasLLMInt32;
    Offset:TPasLLMSizeInt;
    Value,Scale:TPasLLMFloat;
    Sum:TPasLLMDouble;
begin

 result:=AllocateTensor(aInput.Rows,aInput.Width);
 Width:=aWeight.Width;

 for Row:=0 to (length(result.Values) div Width)-1 do begin

  Offset:=TPasLLMSizeInt(Row)*Width;
  Sum:=0.0;

  for Column:=0 to Width-1 do begin
   Value:=aInput.Values[Offset+Column];
   Sum:=Sum+(TPasLLMDouble(Value)*Value);
  end;

  Scale:=1.0/sqrt((Sum/Width)+PasLLMCondEpsilon);

  for Column:=0 to Width-1 do begin
   result.Values[Offset+Column]:=(aInput.Values[Offset+Column]*Scale)*aWeight.Values[Column];
  end;

 end;

end;

function TPasLLMCondLayers.Rotate(const aInput,aTable:TPasLLMCondTensor):TPasLLMCondTensor;
var Row:TPasLLMInt32;
begin
 result:=aInput;
 result.Values:=copy(aInput.Values);
 for Row:=0 to aInput.Rows-1 do begin
  CachedRoPEMultiHeads(@result.Values[TPasLLMSizeInt(Row)*aInput.Width],@aTable.Values[TPasLLMSizeInt(Row)*PasLLMCondHeadDim],
                       aInput.Width div PasLLMCondHeadDim,PasLLMCondHeadDim,PasLLMCondHeadDim,true);
 end;
end;

// Validate attention dimensions and derive the rows and keys per branch.
procedure CondAttentionRows(const aQ,aK,aV:TPasLLMCondTensor;const aBatch,aWindow,aMaskSize:TPasLLMInt32;out aRows,aKeys:TPasLLMInt32);
begin

 if ((((((((aBatch<1) or ((aQ.Rows mod aBatch)<>0)) or ((aK.Rows mod aBatch)<>0)) or (aK.Rows<>aV.Rows)) or
    (aK.Width<>aV.Width)) or (aK.Width<PasLLMCondHeadDim)) or ((aQ.Width mod aK.Width)<>0)) or
    ((aK.Width mod PasLLMCondHeadDim)<>0)) or ((aMaskSize<>0) and (aMaskSize<>aK.Rows)) then begin
  raise EArgumentException.Create('Invalid ACE-Step attention dimensions');
 end;

 // Each branch attends to its own key sequence. Codec windows must lie entirely inside a branch.
 aRows:=aQ.Rows div aBatch;
 aKeys:=aK.Rows div aBatch;

 if (aWindow>0) and (((aRows<>aKeys) or ((aBatch>1) and ((aRows mod aWindow)<>0))) or (aMaskSize<>0)) then begin
  raise EArgumentException.Create('Invalid ACE-Step attention window');
 end;

end;

// Compute grouped attention over the visible key and value rows.
function TPasLLMCondLayers.Attend(const aQ,aK,aV:TPasLLMCondTensor;const aMask:TPasLLMInt32DynamicArray;
                                  const aCausal:boolean;const aRadius,aWindow,aBatch:TPasLLMInt32;const aZeroMasked:boolean;const aProbabilities:PPasLLMFloatDynamicArray):TPasLLMCondTensor;
var Scores:TPasLLMFloatDynamicArray;
    Head,KVHead,Row,Key,First,Last,Count,Rows,Keys,Group,Heads,Branch:TPasLLMInt32;
    QueryBase,KeyBase:TPasLLMSizeInt;
    Offset:TPasLLMSizeInt;
    Peak,Score:TPasLLMFloat;
    Sum:TPasLLMDouble;
    Scale:TPasLLMFloat;
begin

 CondAttentionRows(aQ,aK,aV,aBatch,aWindow,length(aMask),Rows,Keys);
 result:=AllocateTensor(aQ.Rows,aQ.Width);

 if aWindow>0 then begin

  // Pooling and expansion attend only within their independent acoustic windows.
  SetLength(Scores,aWindow);

  for Row:=0 to aQ.Rows-1 do begin

   First:=(Row div aWindow)*aWindow;

   for Head:=0 to (aQ.Width div PasLLMCondHeadDim)-1 do begin
    KVHead:=Head div (aQ.Width div aK.Width);
    Offset:=(TPasLLMSizeInt(Row)*aQ.Width)+(Head*PasLLMCondHeadDim);
    Key:=(First*aK.Width)+(KVHead*PasLLMCondHeadDim);
    PascalAttention(@result.Values[Offset],@Scores[0],@aQ.Values[Offset],@aK.Values[Key],@aV.Values[Key],
                    PasLLMCondHeadDim,aK.Width,min(aWindow,aK.Rows-First));
   end;

  end;

  exit;

 end;

 // Reuse one head's score matrix across all heads and branches.
 SetLength(Scores,CondCount(Rows,Keys));
 Scale:=1.0/sqrt(TPasLLMFloat(PasLLMCondHeadDim));
 Heads:=aQ.Width div PasLLMCondHeadDim;

 if assigned(aProbabilities) then begin
  SetLength(aProbabilities^,CondCount(aBatch*Heads,CondCount(Rows,Keys)));
 end;

 for Group:=0 to (aBatch*Heads)-1 do begin

  Branch:=Group div Heads;
  Head:=Group mod Heads;
  QueryBase:=(TPasLLMSizeInt(Branch)*Rows)*aQ.Width;
  KeyBase:=(TPasLLMSizeInt(Branch)*Keys)*aK.Width;

  // Each query head shares one key/value head with its group.
  KVHead:=Head div (aQ.Width div aK.Width);
  HTDemucsMultiply(Rows,Keys,PasLLMCondHeadDim,@aQ.Values[QueryBase+(Head*PasLLMCondHeadDim)],aQ.Width,
                   @aK.Values[KeyBase+(KVHead*PasLLMCondHeadDim)],aK.Width,@Scores[0],Keys,false,true);

  for Row:=0 to Rows-1 do begin

   Offset:=TPasLLMSizeInt(Row)*Keys;
   First:=0;
   Last:=Keys-1;

   if aCausal then begin
    Last:=min(Row,Last);
   end;

   if aRadius>0 then begin
    First:=max(0,Row-aRadius);
    Last:=min(Last,Row+aRadius);
   end;

   Peak:=-Infinity;
   Count:=0;

   for Key:=First to Last do begin
    if (length(aMask)=0) or (aMask[(Branch*Keys)+Key]<>0) then begin
     Peak:=max(Peak,Scores[Offset+Key]);
     inc(Count);
    end;
   end;

   // A completely masked row in the additive finite-minimum mask has uniform probabilities.
   Sum:=0.0;

   for Key:=0 to Keys-1 do begin

    if Count=0 then begin
     Score:=ord(not aZeroMasked);
    end else if ((Key>=First) and (Key<=Last)) and ((length(aMask)=0) or (aMask[(Branch*Keys)+Key]<>0)) then begin
     Score:=exp((Scores[Offset+Key]-Peak)*Scale);
    end else begin
     Score:=0.0;
    end;

    Scores[Offset+Key]:=Score;
    Sum:=Sum+Score;

   end;

   // Normalize the exponentiated scores for this query.
   for Key:=0 to Keys-1 do begin
    Scores[Offset+Key]:=Scores[Offset+Key]/max(1.0,Sum);
   end;

  end;

  if assigned(aProbabilities) then begin
   Move(Scores[0],aProbabilities^[(Group*Rows)*Keys],length(Scores)*SizeOf(TPasLLMFloat));
  end;

  HTDemucsMultiply(Rows,PasLLMCondHeadDim,Keys,@Scores[0],Keys,
                   @aV.Values[KeyBase+(KVHead*PasLLMCondHeadDim)],aV.Width,@result.Values[QueryBase+(Head*PasLLMCondHeadDim)],result.Width,false,false);

 end;

end;

function TPasLLMCondLayers.ScaleAdd(const aInput,aScale,aAddend:TPasLLMCondTensor;const aUnitScale:boolean):TPasLLMCondTensor;
var Index:TPasLLMSizeInt;
    Factor:TPasLLMFloat;
begin
 result:=AllocateTensor(aInput.Rows,aInput.Width);
 for Index:=0 to length(result.Values)-1 do begin
  Factor:=aScale.Values[Index mod aScale.Width];
  if aUnitScale then begin
   Factor:=1.0+Factor;
  end;
  result.Values[Index]:=(aInput.Values[Index]*Factor)+aAddend.Values[Index mod length(aAddend.Values)];
 end;
end;

// Combine corresponding tensor elements, applying the optional gate.
function TPasLLMCondLayers.Combine(const aLeft,aRight:TPasLLMCondTensor;const aGate:boolean):TPasLLMCondTensor;
var Index:TPasLLMSizeInt;
    Value:TPasLLMFloat;
begin

 result:=AllocateTensor(aLeft.Rows,aLeft.Width);

 for Index:=0 to length(result.Values)-1 do begin

  Value:=aLeft.Values[Index];

  if aGate then begin
   result.Values[Index]:=(Value/(1.0+exp(-TPasLLMDouble(Value))))*aRight.Values[Index];
  end else begin
   result.Values[Index]:=Value+aRight.Values[Index mod length(aRight.Values)];
  end;

 end;

end;

end.
