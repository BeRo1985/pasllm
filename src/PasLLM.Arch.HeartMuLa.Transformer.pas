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
unit PasLLM.Arch.HeartMuLa.Transformer;
{$i PasLLM.inc}

interface

uses Generics.Collections,PasLLM.Types,PasLLM.SafeTensors,PasLLM.Backend.GPU,PasLLM.Arch.ACEStep.Condition.Layers,
     PasLLM.Arch.ACEStep.Condition.GPU;

type TPasLLMHeartDeviceBuffers=TObjectList<TPasLLMGPUBuffer>;
     TPasLLMHeartKV=record
      Keys:TPasLLMFloatDynamicArray;
      Values:TPasLLMFloatDynamicArray;
      Device:TPasLLMGPUBuffer;
      RequestedCapacity:TPasLLMInt32;
     end;
     PPasLLMHeartKV=^TPasLLMHeartKV;
     TPasLLMHeartLayerCaches=array of TPasLLMHeartKV;
     TPasLLMHeartCache=record
      Length:TPasLLMInt32;
      Layers:TPasLLMHeartLayerCaches;
      // Optional owner for device history across successive evaluations.
      DeviceBuffers:TPasLLMHeartDeviceBuffers;
     end;

     TPasLLMHeartStackKind=(Song,Depth,Score);
     TPasLLMHeartConditionLayer=procedure(const aLayer,aPosition,aBranch:TPasLLMInt32;
                                          var aHidden:TPasLLMFloatDynamicArray) of object;

     { TPasLLMHeartStack }
     TPasLLMHeartStack=class
      private
       type TPasLLMHeartLayer=record
             AttentionNorm:TPasLLMFloatDynamicArray;
             FeedForwardNorm:TPasLLMFloatDynamicArray;
             Query:TPasLLMFloatDynamicArray;
             Key:TPasLLMFloatDynamicArray;
             Value:TPasLLMFloatDynamicArray;
             Output:TPasLLMFloatDynamicArray;
             Gate:TPasLLMFloatDynamicArray;
             Up:TPasLLMFloatDynamicArray;
             Down:TPasLLMFloatDynamicArray;
            end;
            PPasLLMHeartLayer=^TPasLLMHeartLayer;
            TPasLLMHeartLayers=array of TPasLLMHeartLayer;
       var fOps:TPasLLMCondLayers;
           fLayers:TPasLLMHeartLayers;
           fNorm:TPasLLMFloatDynamicArray;
           fRotary:TPasLLMFloatDynamicArray;
           fWidth:TPasLLMInt32;
           fKVWidth:TPasLLMInt32;
           fHeadSize:TPasLLMInt32;
           fLimit:TPasLLMInt32;
           fCausal:boolean;
       function Block(const aInput:TPasLLMFloatDynamicArray;const aLayer:PPasLLMHeartLayer;
                      const aPosition:TPasLLMInt32;var aCache:TPasLLMHeartKV;const aMask:TPasLLMUInt8DynamicArray;
                      const aDeviceBuffers:TPasLLMHeartDeviceBuffers):TPasLLMFloatDynamicArray;
      public
       constructor Create(const aCheckpoint:TPasLLMSafeTensorsCheckpoint;const aPrefix:string;
                          const aKind:TPasLLMHeartStackKind;const aOps:TPasLLMCondLayers;const aProgress:TPasLLMCountProgress=nil);
       destructor Destroy; override;
       function Evaluate(const aInput:TPasLLMFloatDynamicArray;var aCache:TPasLLMHeartCache;
                         const aBefore:TPasLLMHeartConditionLayer=nil;const aAfter:TPasLLMHeartConditionLayer=nil;
                         const aBranch:TPasLLMInt32=0;const aMask:TPasLLMUInt8DynamicArray=nil;
                         const aProgress:TPasLLMCountProgress=nil;const aBranches:TPasLLMInt32=1):TPasLLMFloatDynamicArray;
     end;

function HeartWeight(const aCheckpoint:TPasLLMSafeTensorsCheckpoint;const aName:string;
                     const aShape:array of TPasLLMInt32):TPasLLMSafeTensorsTensor;
function HeartProject(const aOps:TPasLLMCondLayers;const aInput,aWeight:TPasLLMFloatDynamicArray;
                      const aWidth:TPasLLMInt32;const aOwner:TObject=nil):TPasLLMFloatDynamicArray;
function HeartNorm(const aInput,aWeight:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
function HeartRotaryTable(const aHeadSize,aPositions:TPasLLMInt32):TPasLLMFloatDynamicArray;
procedure HeartRotate(var aValues:TPasLLMFloatDynamicArray;const aTable:TPasLLMFloatDynamicArray;
                      const aWidth,aHeadSize,aPosition:TPasLLMInt32);
function HeartAttention(const aQuery,aKeys,aValues:TPasLLMFloatDynamicArray;const aWidth,aKVWidth,aHeadSize,
                        aKeyRows,aPosition:TPasLLMInt32;const aCausal:boolean;
                        const aMask:TPasLLMUInt8DynamicArray=nil):TPasLLMFloatDynamicArray;
function HeartCachedAttention(const aGPU:TPasLLMCondLayersGPU;const aQuery:TPasLLMFloatDynamicArray;
                              const aWidth,aKVWidth,aHeadSize,aPosition,aRows:TPasLLMInt32;
                              var aCache:TPasLLMHeartKV;const aOwner:TPasLLMHeartDeviceBuffers):TPasLLMFloatDynamicArray;

implementation

uses SysUtils,Classes,Math,PasLLM.Backend.CPU;

function HeartWeight(const aCheckpoint:TPasLLMSafeTensorsCheckpoint;const aName:string;
                     const aShape:array of TPasLLMInt32):TPasLLMSafeTensorsTensor;
var Axis:TPasLLMInt32;
begin

 result:=aCheckpoint.Find(aName);
 if (not assigned(result)) or (length(result.Shape)<>length(aShape)) then begin
  raise EReadError.Create('Missing or incompatible HeartMuLa tensor '+aName);
 end;

 for Axis:=0 to length(aShape)-1 do begin
  if result.Shape[Axis]<>aShape[Axis] then begin
   raise EReadError.Create('Invalid HeartMuLa tensor shape '+aName);
  end;
 end;

end;

function HeartProject(const aOps:TPasLLMCondLayers;const aInput,aWeight:TPasLLMFloatDynamicArray;
                      const aWidth:TPasLLMInt32;const aOwner:TObject):TPasLLMFloatDynamicArray;
var GPU:TPasLLMCondLayersGPU;
    Input,Weight:TPasLLMCondTensor;
begin

 if aOps is TPasLLMCondLayersGPU then begin
  GPU:=TPasLLMCondLayersGPU(aOps);
  GPU.BeginLayer;
  try
   Input:=GPU.Load(aInput,aWidth);
   Weight:=GPU.LoadWeight(aWeight,aWidth,aOwner);
   if Input.Rows=1 then begin
    result:=GPU.Read(GPU.ProjectVector(Input,Weight));
   end else begin
    result:=GPU.Read(GPU.Project(Input,Weight));
   end;
  finally
   GPU.EndLayer;
  end;
 end else begin
  result:=aOps.Read(aOps.Project(aOps.Load(aInput,aWidth),aOps.Load(aWeight,aWidth)));
 end;

end;

function HeartNorm(const aInput,aWeight:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Row,Column,Width:TPasLLMSizeInt;
    Sum:TPasLLMDouble;
    Scale:TPasLLMFloat;
begin

 Width:=length(aWeight);
 if (Width=0) or ((length(aInput) mod Width)<>0) then begin
  raise EArgumentException.Create('Invalid HeartMuLa normalization width');
 end;

 result:=nil;
 SetLength(result,length(aInput));

 for Row:=0 to (length(aInput) div Width)-1 do begin

  Sum:=0.0;
  for Column:=0 to Width-1 do begin
   Sum:=Sum+sqr(TPasLLMDouble(aInput[(Row*Width)+Column]));
  end;

  Scale:=1.0/sqrt((Sum/Width)+1e-5);
  for Column:=0 to Width-1 do begin
   result[(Row*Width)+Column]:=(aInput[(Row*Width)+Column]*Scale)*aWeight[Column];
  end;

 end;

end;

function HeartRotaryTable(const aHeadSize,aPositions:TPasLLMInt32):TPasLLMFloatDynamicArray;
var PairIndex,Position,Offset:TPasLLMInt32;
    Frequency,WaveLength,Smooth:TPasLLMDouble;
begin

 result:=nil;
 if (aHeadSize<2) or odd(aHeadSize) or (aPositions<1) or (TPasLLMInt64(aPositions)*aHeadSize>high(TPasLLMInt32)) then begin
  raise EArgumentException.Create('Invalid HeartMuLa rotary table dimensions');
 end;
 SetLength(result,aPositions*aHeadSize);

 // Llama 3.2 smoothly scales wavelengths between 2048 and 8192.
 for PairIndex:=0 to (aHeadSize div 2)-1 do begin

  Frequency:=Power(500000.0,(-2.0*PairIndex)/aHeadSize);
  WaveLength:=(2.0*Pi)/Frequency;
  if WaveLength>8192.0 then begin
   Frequency:=Frequency/32.0;
  end else if WaveLength>=2048.0 then begin
   Smooth:=((8192.0/WaveLength)-1.0)/3.0;
   Frequency:=(((1.0-Smooth)*Frequency)/32.0)+(Smooth*Frequency);
  end;

  for Position:=0 to aPositions-1 do begin
   Offset:=(Position*aHeadSize)+(PairIndex*2);
   result[Offset]:=cos(Position*Frequency);
   result[Offset+1]:=sin(Position*Frequency);
  end;

 end;

end;

procedure HeartRotate(var aValues:TPasLLMFloatDynamicArray;const aTable:TPasLLMFloatDynamicArray;
                      const aWidth,aHeadSize,aPosition:TPasLLMInt32);
var Row,Head,Column,Offset,Angle:TPasLLMInt32;
    Left,Right:TPasLLMFloat;
begin

 if (aWidth<1) or (aHeadSize<2) or odd(aHeadSize) or ((aWidth mod aHeadSize)<>0) or
    ((length(aValues) mod aWidth)<>0) or (aPosition<0) or
    ((TPasLLMInt64(aPosition)+(length(aValues) div aWidth))*aHeadSize>length(aTable)) then begin
  raise EArgumentException.Create('Invalid HeartMuLa rotary input');
 end;

 for Row:=0 to (length(aValues) div aWidth)-1 do begin
  for Head:=0 to (aWidth div aHeadSize)-1 do begin
   Offset:=(Row*aWidth)+(Head*aHeadSize);
   Angle:=(Row+aPosition)*aHeadSize;
   for Column:=0 to (aHeadSize div 2)-1 do begin

    Left:=aValues[Offset];
    Right:=aValues[Offset+1];
    aValues[Offset]:=(Left*aTable[Angle])-(Right*aTable[Angle+1]);
    aValues[Offset+1]:=(Left*aTable[Angle+1])+(Right*aTable[Angle]);

    inc(Offset,2);
    inc(Angle,2);

   end;
  end;
 end;

end;

function HeartAttention(const aQuery,aKeys,aValues:TPasLLMFloatDynamicArray;const aWidth,aKVWidth,aHeadSize,
                        aKeyRows,aPosition:TPasLLMInt32;const aCausal:boolean;
                        const aMask:TPasLLMUInt8DynamicArray):TPasLLMFloatDynamicArray;
var Row,Head,Previous,Column,Source,Target,Count,KeyHead:TPasLLMInt32;
    Scores:TPasLLMFloatDynamicArray;
    Score,Maximum,Total,Factor,Scale:TPasLLMFloat;
begin

 result:=nil;
 if (aHeadSize<1) or (aWidth<1) or (aKVWidth<1) or ((aWidth mod aKVWidth)<>0) or
    ((aKVWidth mod aHeadSize)<>0) or ((length(aQuery) mod aWidth)<>0) or (aKeyRows<1) or
    (aPosition<0) or (TPasLLMInt64(aKeyRows)*aKVWidth>length(aKeys)) or
    (TPasLLMInt64(aKeyRows)*aKVWidth>length(aValues)) or ((length(aMask)>0) and (length(aMask)<>aKeyRows)) or
    (aCausal and ((TPasLLMInt64(aPosition)+(length(aQuery) div aWidth))>aKeyRows)) then begin
  raise EArgumentException.Create('Invalid HeartMuLa attention dimensions');
 end;

 SetLength(result,length(aQuery));
 SetLength(Scores,aKeyRows);
 Scale:=1.0/sqrt(aHeadSize);

 for Row:=0 to (length(aQuery) div aWidth)-1 do begin
  Count:=aKeyRows;
  if aCausal then begin
   Count:=(aPosition+Row)+1;
  end;

  for Head:=0 to (aWidth div aHeadSize)-1 do begin

   // Consecutive query heads share a key/value head.
   Target:=(Row*aWidth)+(Head*aHeadSize);
   KeyHead:=(Head div (aWidth div aKVWidth))*aHeadSize;

   // Decode one unmasked query against the visible prefix of its strided KV head.
   if (length(aQuery)=aWidth) and (length(aMask)=0) then begin
    PasLLM.Backend.CPU.Attention(@result[Target],@Scores[0],@aQuery[Target],@aKeys[KeyHead],@aValues[KeyHead],
                                 aHeadSize,aKVWidth,Count,0.0);
    continue;
   end;

   // Compute the scores and find the maximum among the visible keys.
   Maximum:=-MaxSingle;
   for Previous:=0 to Count-1 do begin
    Source:=(Previous*aKVWidth)+KeyHead;
    Score:=0.0;
    for Column:=0 to aHeadSize-1 do begin
     Score:=Score+(aQuery[Target+Column]*aKeys[Source+Column]);
    end;
    Score:=Score*Scale;
    Scores[Previous]:=Score;
    if (length(aMask)=0) or (aMask[Previous]=0) then begin
     Maximum:=max(Maximum,Score);
    end;
   end;

   // Normalize scores before reducing the cached values.
   Total:=0.0;
   for Previous:=0 to Count-1 do begin
    if (length(aMask)>0) and (aMask[Previous]<>0) then begin
     Scores[Previous]:=0.0;
    end else begin
     Scores[Previous]:=exp(Scores[Previous]-Maximum);
    end;
    Total:=Total+Scores[Previous];
   end;

   if Total=0.0 then begin
    continue;
   end;

   for Previous:=0 to Count-1 do begin
    Source:=(Previous*aKVWidth)+KeyHead;
    Factor:=Scores[Previous]/Total;
    for Column:=0 to aHeadSize-1 do begin
     result[Target+Column]:=result[Target+Column]+(Factor*aValues[Source+Column]);
    end;
   end;

  end;
 end;

end;

{ TPasLLMHeartStack }

constructor TPasLLMHeartStack.Create(const aCheckpoint:TPasLLMSafeTensorsCheckpoint;const aPrefix:string;
                                    const aKind:TPasLLMHeartStackKind;const aOps:TPasLLMCondLayers;const aProgress:TPasLLMCountProgress);
var Index,Intermediate:TPasLLMInt32;
    Prefix:string;
    Layer:PPasLLMHeartLayer;
begin

 inherited Create;

 fOps:=aOps;
 fCausal:=aKind<>TPasLLMHeartStackKind.Score;
 case aKind of
  TPasLLMHeartStackKind.Song:begin
   fWidth:=3072;
   fKVWidth:=1024;
   fHeadSize:=128;
   fLimit:=8192;
   SetLength(fLayers,28);
  end;
  TPasLLMHeartStackKind.Depth:begin
   fWidth:=3072;
   fKVWidth:=1536;
   fHeadSize:=384;
   fLimit:=8;
   SetLength(fLayers,3);
  end;
  TPasLLMHeartStackKind.Score:begin
   fWidth:=512;
   fKVWidth:=512;
   fHeadSize:=64;
   fLimit:=5000;
   SetLength(fLayers,2);
  end;
  else begin
   raise EArgumentException.Create('Unknown HeartMuLa transformer');
  end;
 end;

 if aKind=TPasLLMHeartStackKind.Score then begin
  Intermediate:=2048;
 end else begin
  Intermediate:=8192;
 end;

 fRotary:=HeartRotaryTable(fHeadSize,fLimit);
 fNorm:=HeartWeight(aCheckpoint,aPrefix+'norm.scale',[fWidth]).ReadAsFloats;
 for Index:=0 to length(fLayers)-1 do begin

  Layer:=@fLayers[Index];
  Prefix:=aPrefix+'layers.'+IntToStr(Index)+'.';
  Layer^.AttentionNorm:=HeartWeight(aCheckpoint,Prefix+'sa_norm.scale',[fWidth]).ReadAsFloats;
  Layer^.FeedForwardNorm:=HeartWeight(aCheckpoint,Prefix+'mlp_norm.scale',[fWidth]).ReadAsFloats;
  Layer^.Query:=HeartWeight(aCheckpoint,Prefix+'attn.q_proj.weight',[fWidth,fWidth]).ReadAsFloats;
  Layer^.Key:=HeartWeight(aCheckpoint,Prefix+'attn.k_proj.weight',[fKVWidth,fWidth]).ReadAsFloats;
  Layer^.Value:=HeartWeight(aCheckpoint,Prefix+'attn.v_proj.weight',[fKVWidth,fWidth]).ReadAsFloats;
  Layer^.Output:=HeartWeight(aCheckpoint,Prefix+'attn.output_proj.weight',[fWidth,fWidth]).ReadAsFloats;
  Layer^.Gate:=HeartWeight(aCheckpoint,Prefix+'mlp.w1.weight',[Intermediate,fWidth]).ReadAsFloats;
  Layer^.Up:=HeartWeight(aCheckpoint,Prefix+'mlp.w3.weight',[Intermediate,fWidth]).ReadAsFloats;
  Layer^.Down:=HeartWeight(aCheckpoint,Prefix+'mlp.w2.weight',[fWidth,Intermediate]).ReadAsFloats;

  if assigned(aProgress) then begin
   aProgress(Index+1,length(fLayers));
  end;

 end;

end;

destructor TPasLLMHeartStack.Destroy;
begin
 if assigned(fOps) then begin
  fOps.ReleasePacked(self);
 end;
 inherited Destroy;
end;

// Append new rows to resident history. A transient upload also works when the cache cannot fit.
function HeartCachedAttention(const aGPU:TPasLLMCondLayersGPU;const aQuery:TPasLLMFloatDynamicArray;
                              const aWidth,aKVWidth,aHeadSize,aPosition,aRows:TPasLLMInt32;
                              var aCache:TPasLLMHeartKV;const aOwner:TPasLLMHeartDeviceBuffers):TPasLLMFloatDynamicArray;
var Query,Keys,Values:TPasLLMCondTensor;
    KeyBuffer,ValueBuffer:TPasLLMGPUBuffer;
    Offset,Count,Used,Capacity,ValueOffset:TPasLLMInt32;
    Bytes:TPasLLMSizeInt;
begin

 Capacity:=length(aCache.Keys);
 Offset:=aPosition*aKVWidth;
 Used:=Offset+(aRows*aKVWidth);
 ValueOffset:=0;

 aGPU.BeginLayer;
 try
  Query:=aGPU.Load(aQuery,aWidth);
  if assigned(aOwner) and (Capacity<>aCache.RequestedCapacity) then begin
   if assigned(aCache.Device) then begin
    aOwner.Remove(aCache.Device);
    aCache.Device:=nil;
   end;
   aCache.RequestedCapacity:=Capacity;
   Bytes:=Capacity*2*SizeOf(TPasLLMFloat);
   if aGPU.Backend.GPUContext.CanCacheDeviceBuffer(Bytes) then begin
    aCache.Device:=aGPU.Backend.GPUContext.TryAllocateDeviceBuffer(Bytes);
   end;
   if assigned(aCache.Device) then begin
    aOwner.Add(aCache.Device);
    Offset:=0;
   end;
  end;

  if assigned(aCache.Device) then begin
   Count:=(Used-Offset)*SizeOf(TPasLLMFloat);
   ValueOffset:=Capacity;
   KeyBuffer:=aCache.Device;
   ValueBuffer:=aCache.Device;
   aGPU.Backend.GPUContext.WriteBuffer(KeyBuffer,Offset*SizeOf(TPasLLMFloat),@aCache.Keys[Offset],Count);
   aGPU.Backend.GPUContext.WriteBuffer(ValueBuffer,(ValueOffset+Offset)*SizeOf(TPasLLMFloat),@aCache.Values[Offset],Count);
  end else begin
   Keys:=aGPU.Load(copy(aCache.Keys,0,Used),aKVWidth);
   Values:=aGPU.Load(copy(aCache.Values,0,Used),aKVWidth);
   KeyBuffer:=TPasLLMGPUBuffer(Keys.Buffer);
   ValueBuffer:=TPasLLMGPUBuffer(Values.Buffer);
  end;

  result:=aGPU.Read(aGPU.CausalAttention(Query,KeyBuffer,ValueBuffer,aKVWidth,aHeadSize,aPosition,ValueOffset));
 finally
  aGPU.EndLayer;
 end;

end;

function TPasLLMHeartStack.Block(const aInput:TPasLLMFloatDynamicArray;const aLayer:PPasLLMHeartLayer;
                                const aPosition:TPasLLMInt32;var aCache:TPasLLMHeartKV;const aMask:TPasLLMUInt8DynamicArray;
                                const aDeviceBuffers:TPasLLMHeartDeviceBuffers):TPasLLMFloatDynamicArray;
var Normal,Query,Key,Value,Attended,Gate,Up,Branch:TPasLLMFloatDynamicArray;
    Rows,Required,Capacity,Index:TPasLLMInt32;
    GPU:TPasLLMCondLayersGPU;
    FullyVisible:boolean;
begin

 Rows:=length(aInput) div fWidth;
 Normal:=HeartNorm(aInput,aLayer^.AttentionNorm);
 Query:=HeartProject(fOps,Normal,aLayer^.Query,fWidth,self);
 Key:=HeartProject(fOps,Normal,aLayer^.Key,fWidth,self);
 Value:=HeartProject(fOps,Normal,aLayer^.Value,fWidth,self);
 HeartRotate(Query,fRotary,fWidth,fHeadSize,aPosition);
 HeartRotate(Key,fRotary,fKVWidth,fHeadSize,aPosition);

 // Grow in full rows and preserve the prefix when appending audio frames.
 Required:=aPosition+Rows;
 Capacity:=length(aCache.Keys) div fKVWidth;
 if (Capacity<aPosition) or (length(aCache.Keys)<>length(aCache.Values)) then begin
  raise EArgumentException.Create('Invalid HeartMuLa key/value cache');
 end;
 if Required>Capacity then begin
  Capacity:=min(fLimit,max(Required,(Capacity*2)+8));
  SetLength(aCache.Keys,Capacity*fKVWidth);
  SetLength(aCache.Values,Capacity*fKVWidth);
 end;

 Move(Key[0],aCache.Keys[aPosition*fKVWidth],length(Key)*SizeOf(TPasLLMFloat));
 Move(Value[0],aCache.Values[aPosition*fKVWidth],length(Value)*SizeOf(TPasLLMFloat));

 // A complete symbolic score has bidirectional attention and no padding.
 FullyVisible:=(not fCausal) and (fOps is TPasLLMCondLayersGPU);
 if FullyVisible then begin
  for Index:=0 to length(aMask)-1 do begin
   if aMask[Index]<>0 then begin
    FullyVisible:=false;
    break;
   end;
  end;
 end;

 if fCausal and (length(aMask)=0) and (fOps is TPasLLMCondLayersGPU) then begin
  Attended:=HeartCachedAttention(TPasLLMCondLayersGPU(fOps),Query,fWidth,fKVWidth,fHeadSize,aPosition,Rows,aCache,aDeviceBuffers);
 end else if FullyVisible then begin
  GPU:=TPasLLMCondLayersGPU(fOps);
  GPU.BeginLayer;
  try
   Attended:=GPU.Read(GPU.FullAttention(GPU.Load(Query,fWidth),GPU.Load(Key,fKVWidth),GPU.Load(Value,fKVWidth),fHeadSize));
  finally
   GPU.EndLayer;
  end;
 end else begin
  Attended:=HeartAttention(Query,aCache.Keys,aCache.Values,fWidth,fKVWidth,fHeadSize,Required,aPosition,fCausal,aMask);
 end;

 Branch:=HeartProject(fOps,Attended,aLayer^.Output,fWidth,self);
 result:=copy(aInput);
 for Index:=0 to length(result)-1 do begin
  result[Index]:=result[Index]+Branch[Index];
 end;

 // Apply the gated feed-forward projection to the attention residual.
 Normal:=HeartNorm(result,aLayer^.FeedForwardNorm);
 Gate:=HeartProject(fOps,Normal,aLayer^.Gate,fWidth,self);
 Up:=HeartProject(fOps,Normal,aLayer^.Up,fWidth,self);
 fOps.BeginLayer;
 try
  Branch:=fOps.Read(fOps.Combine(fOps.Load(Gate,length(Up) div Rows),fOps.Load(Up,length(Up) div Rows),true));
 finally
  fOps.EndLayer;
 end;
 Branch:=HeartProject(fOps,Branch,aLayer^.Down,length(Up) div Rows,self);
 for Index:=0 to length(result)-1 do begin
  result[Index]:=result[Index]+Branch[Index];
 end;

end;

function TPasLLMHeartStack.Evaluate(const aInput:TPasLLMFloatDynamicArray;var aCache:TPasLLMHeartCache;
                                    const aBefore,aAfter:TPasLLMHeartConditionLayer;const aBranch:TPasLLMInt32;
                                    const aMask:TPasLLMUInt8DynamicArray;const aProgress:TPasLLMCountProgress;
                                    const aBranches:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Index,Rows:TPasLLMInt32;
begin

 if (length(aInput)=0) or ((length(aInput) mod fWidth)<>0) then begin
  raise EArgumentException.Create('Invalid HeartMuLa transformer input');
 end;
 Rows:=length(aInput) div fWidth;
 if (length(aMask)>0) and (length(aMask)<>(Rows+aCache.Length)) then begin
  raise EArgumentException.Create('Invalid HeartMuLa attention mask length');
 end;
 if (aCache.Length<0) or (Rows>(fLimit-aCache.Length)) or ((not fCausal) and (aCache.Length<>0)) then begin
  raise EArgumentException.Create('Invalid HeartMuLa context length');
 end;

 if aCache.Length=0 then begin
  SetLength(aCache.Layers,length(fLayers));
 end else if length(aCache.Layers)<>length(fLayers) then begin
  raise EArgumentException.Create('Invalid HeartMuLa layer cache');
 end;

 result:=aInput;
 for Index:=0 to length(fLayers)-1 do begin
  if assigned(aBefore) then begin
   aBefore(Index,aCache.Length,aBranch,result);
  end;

  result:=Block(result,@fLayers[Index],aCache.Length,aCache.Layers[Index],aMask,aCache.DeviceBuffers);

  if assigned(aAfter) then begin
   aAfter(Index,aCache.Length,aBranch,result);
  end;

  if assigned(aProgress) then begin
   aProgress(((aBranch*length(fLayers))+Index)+1,aBranches*length(fLayers));
  end;
 end;
 result:=HeartNorm(result,fNorm);
 inc(aCache.Length,Rows);

end;

end.
