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
unit PasLLM.Collections;
{$i PasLLM.inc}

interface

uses SysUtils,PasLLM.Types;

type
     TPasLLMHashMapEntityIndices=array of TPasLLMInt32;

     TPasLLMHashMapUInt128=array[0..1] of TPasLLMUInt64;

     // Associates keys with values using open addressing.
     { TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue> }
     TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>=class
      public
       // One hash-table slot and its key and value.
       type TEntity=record
             public
              // A deleted slot preserves the probe sequence until it can be reused.
              const Empty=0;
                    Deleted=1;
                    Used=2;
             public
              State:TPasLLMUInt32;
              Key:TPasLLMHashMapKey;
              Value:TPasLLMHashMapValue;
            end;
            PEntity=^TEntity;
            TEntities=array of TEntity;
      private
       type TEntityEnumerator=record
             private
              fHashMap:TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>;
              fIndex:TPasLLMSizeInt;
              function GetCurrent:TEntity; inline;
             public
              constructor Create(const aHashMap:TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>);
              function MoveNext:boolean; inline;
              property Current:TEntity read GetCurrent;
            end;
            TKeyEnumerator=record
             private
              fHashMap:TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>;
              fIndex:TPasLLMSizeInt;
              function GetCurrent:TPasLLMHashMapKey; inline;
             public
              constructor Create(const aHashMap:TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>);
              function MoveNext:boolean; inline;
              property Current:TPasLLMHashMapKey read GetCurrent;
            end;
            TPasLLMHashMapValueEnumerator=record
             private
              fHashMap:TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>;
              fIndex:TPasLLMSizeInt;
              function GetCurrent:TPasLLMHashMapValue; inline;
             public
              constructor Create(const aHashMap:TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>);
              function MoveNext:boolean; inline;
              property Current:TPasLLMHashMapValue read GetCurrent;
            end;
            TEntitiesObject=class
             private
              fOwner:TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>;
             public
              constructor Create(const aOwner:TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>);
              function GetEnumerator:TEntityEnumerator;
            end;
            TKeysObject=class
             private
              fOwner:TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>;
             public
              constructor Create(const aOwner:TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>);
              function GetEnumerator:TKeyEnumerator;
            end;
            TValuesObject=class
             private
              fOwner:TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>;
              function GetValue(const aKey:TPasLLMHashMapKey):TPasLLMHashMapValue; inline;
              procedure SetValue(const aKey:TPasLLMHashMapKey;const aValue:TPasLLMHashMapValue); inline;
             public
              constructor Create(const aOwner:TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>);
              function GetEnumerator:TPasLLMHashMapValueEnumerator;
              property Values[const Key:TPasLLMHashMapKey]:TPasLLMHashMapValue read GetValue write SetValue; default;
            end;
      private
       fSize:TPasLLMSizeUInt;
       fLogSize:TPasLLMSizeUInt;
       fCountNonEmptyEntites:TPasLLMSizeUInt;
       fCountDeletedEntites:TPasLLMSizeUInt;
       fEntities:TEntities;
       fDefaultValue:TPasLLMHashMapValue;
       fCanShrink:boolean;
       fEntitiesObject:TEntitiesObject;
       fKeysObject:TKeysObject;
       fValuesObject:TValuesObject;
       function HashData(const aData:TPasLLMPointer;const aDataLength:TPasLLMUInt32):TPasLLMUInt32;
       function HashKey(const aKey:TPasLLMHashMapKey):TPasLLMUInt32;
       function CompareKey(const aKeyA,aKeyB:TPasLLMHashMapKey):boolean;
       function FindEntity(const aKey:TPasLLMHashMapKey):PEntity;
       function FindEntityForAdd(const aKey:TPasLLMHashMapKey):PEntity;
       procedure Resize;
      protected
       function GetValue(const aKey:TPasLLMHashMapKey):TPasLLMHashMapValue;
       procedure SetValue(const aKey:TPasLLMHashMapKey;const aValue:TPasLLMHashMapValue);
      public
       constructor Create(const aDefaultValue:TPasLLMHashMapValue);
       destructor Destroy; override;
       procedure Clear(const aCanFree:Boolean=true);
       function Add(const aKey:TPasLLMHashMapKey;const aValue:TPasLLMHashMapValue):PEntity;
       function Get(const aKey:TPasLLMHashMapKey;const aCreateIfNotExist:boolean=false):PEntity;
       function TryGet(const aKey:TPasLLMHashMapKey;out aValue:TPasLLMHashMapValue):boolean;
       function ExistKey(const aKey:TPasLLMHashMapKey):boolean;
       function Delete(const aKey:TPasLLMHashMapKey):boolean;
       property EntityValues[const Key:TPasLLMHashMapKey]:TPasLLMHashMapValue read GetValue write SetValue; default;
       property Entities:TEntitiesObject read fEntitiesObject;
       property Keys:TKeysObject read fKeysObject;
       property Values:TValuesObject read fValuesObject;
       property CanShrink:boolean read fCanShrink write fCanShrink;
     end;

     // Maps string keys to values using open addressing.
     { TPasLLMStringHashMap<TPasLLMHashMapValue> }
     TPasLLMStringHashMap<TPasLLMHashMapValue>=class
      private
       type TPasLLMHashMapKey=TPasLLMRawByteString;

            // One hash-table slot and its string key and value.
            TEntity=record
             public
              // A deleted slot preserves the probe sequence until it can be reused.
              const Empty=0;
                    Deleted=1;
                    Used=2;
             public
              State:TPasLLMUInt32;
              Key:TPasLLMHashMapKey;
              Value:TPasLLMHashMapValue;
            end;
            PEntity=^TEntity;
            TEntities=array of TEntity;
      private
       type TEntityEnumerator=record
             private
              fHashMap:TPasLLMStringHashMap<TPasLLMHashMapValue>;
              fIndex:TPasLLMSizeInt;
              function GetCurrent:TEntity; inline;
             public
              constructor Create(const aHashMap:TPasLLMStringHashMap<TPasLLMHashMapValue>);
              function MoveNext:boolean; inline;
              property Current:TEntity read GetCurrent;
            end;
            TKeyEnumerator=record
             private
              fHashMap:TPasLLMStringHashMap<TPasLLMHashMapValue>;
              fIndex:TPasLLMSizeInt;
              function GetCurrent:TPasLLMHashMapKey; inline;
             public
              constructor Create(const aHashMap:TPasLLMStringHashMap<TPasLLMHashMapValue>);
              function MoveNext:boolean; inline;
              property Current:TPasLLMHashMapKey read GetCurrent;
            end;
            THashMapValueEnumerator=record
             private
              fHashMap:TPasLLMStringHashMap<TPasLLMHashMapValue>;
              fIndex:TPasLLMSizeInt;
              function GetCurrent:TPasLLMHashMapValue; inline;
             public
              constructor Create(const aHashMap:TPasLLMStringHashMap<TPasLLMHashMapValue>);
              function MoveNext:boolean; inline;
              property Current:TPasLLMHashMapValue read GetCurrent;
            end;
            TEntitiesObject=class
             private
              fOwner:TPasLLMStringHashMap<TPasLLMHashMapValue>;
             public
              constructor Create(const aOwner:TPasLLMStringHashMap<TPasLLMHashMapValue>);
              function GetEnumerator:TEntityEnumerator;
            end;
            TKeysObject=class
             private
              fOwner:TPasLLMStringHashMap<TPasLLMHashMapValue>;
             public
              constructor Create(const aOwner:TPasLLMStringHashMap<TPasLLMHashMapValue>);
              function GetEnumerator:TKeyEnumerator;
            end;
            TValuesObject=class
             private
              fOwner:TPasLLMStringHashMap<TPasLLMHashMapValue>;
              function GetValue(const aKey:TPasLLMHashMapKey):TPasLLMHashMapValue; inline;
              procedure SetValue(const aKey:TPasLLMHashMapKey;const aValue:TPasLLMHashMapValue); inline;
             public
              constructor Create(const aOwner:TPasLLMStringHashMap<TPasLLMHashMapValue>);
              function GetEnumerator:THashMapValueEnumerator;
              property Values[const Key:TPasLLMHashMapKey]:TPasLLMHashMapValue read GetValue write SetValue; default;
            end;
      private
       fSize:TPasLLMSizeUInt;
       fLogSize:TPasLLMSizeUInt;
       fCountNonEmptyEntites:TPasLLMSizeUInt;
       fCountDeletedEntites:TPasLLMSizeUInt;
       fEntities:TEntities;
       fDefaultValue:TPasLLMHashMapValue;
       fCanShrink:boolean;
       fEntitiesObject:TEntitiesObject;
       fKeysObject:TKeysObject;
       fValuesObject:TValuesObject;
       function HashKey(const aKey:TPasLLMHashMapKey):TPasLLMUInt32;
       function FindEntity(const aKey:TPasLLMHashMapKey):PEntity;
       function FindEntityForAdd(const aKey:TPasLLMHashMapKey):PEntity;
       procedure Resize;
      protected
       function GetValue(const aKey:TPasLLMHashMapKey):TPasLLMHashMapValue;
       procedure SetValue(const aKey:TPasLLMHashMapKey;const aValue:TPasLLMHashMapValue);
      public
       constructor Create(const aDefaultValue:TPasLLMHashMapValue);
       destructor Destroy; override;
       procedure Clear(const aCanFree:Boolean=true);
       function Add(const aKey:TPasLLMHashMapKey;const aValue:TPasLLMHashMapValue):PEntity;
       function Get(const aKey:TPasLLMHashMapKey;const aCreateIfNotExist:boolean=false):PEntity;
       function TryGet(const aKey:TPasLLMHashMapKey;out aValue:TPasLLMHashMapValue):boolean;
       function ExistKey(const aKey:TPasLLMHashMapKey):boolean;
       function Delete(const aKey:TPasLLMHashMapKey):boolean;
       property EntityValues[const Key:TPasLLMHashMapKey]:TPasLLMHashMapValue read GetValue write SetValue; default;
       property Entities:TEntitiesObject read fEntitiesObject;
       property Keys:TKeysObject read fKeysObject;
       property Values:TValuesObject read fValuesObject;
       property CanShrink:boolean read fCanShrink write fCanShrink;
     end;

function IntLog2(x:TPasLLMUInt32):TPasLLMUInt32;
function IntLog264(x:TPasLLMUInt64):TPasLLMUInt32;

implementation

function IntLog2(x:TPasLLMUInt32):TPasLLMUInt32; {$if defined(fpc)}
begin
 if x<>0 then begin
  result:=BSRDWord(x);
 end else begin
  result:=0;
 end;
end;
{$elseif defined(cpu386)}
asm
 test eax,eax
 jz @Done
 bsr eax,eax
 @Done:
end;
{$elseif defined(cpux86_64)}
asm
{$ifndef fpc}
 .NOFRAME
{$endif}
{$ifdef Windows}
 bsr eax,ecx
{$else}
 bsr eax,edi
{$endif}
 jnz @Done
 xor eax,eax
@Done:
end;
{$else}
begin
 x:=x or (x shr 1);
 x:=x or (x shr 2);
 x:=x or (x shr 4);
 x:=x or (x shr 8);
 x:=x or (x shr 16);
 x:=x shr 1;
 dec(x,(x shr 1) and $55555555);
 x:=((x shr 2) and $33333333)+(x and $33333333);
 x:=((x shr 4)+x) and $0f0f0f0f;
 inc(x,x shr 8);
 inc(x,x shr 16);
 result:=x and $3f;
end;
{$ifend}

function IntLog264(x:TPasLLMUInt64):TPasLLMUInt32; {$if defined(fpc)}
begin
 if x<>0 then begin
  result:=BSRQWord(x);
 end else begin
  result:=0;
 end;
end;
{$elseif defined(cpu386)}
asm
 bsr eax,dword ptr [x+4]
 jz @LowPart
 add eax,32
 jmp @Done
@LowPart:
 xor ecx,ecx
 bsr eax,dword ptr [x+0]
 jnz @Done
 xor eax,eax
@Done:
end;
{$elseif defined(cpux86_64)}
asm
{$ifndef fpc}
 .NOFRAME
{$endif}
{$ifdef Windows}
 bsr rax,rcx
{$else}
 bsr rax,rdi
{$endif}
 jnz @Done
 xor eax,eax
@Done:
end;
{$else}
begin
 x:=x or (x shr 1);
 x:=x or (x shr 2);
 x:=x or (x shr 4);
 x:=x or (x shr 8);
 x:=x or (x shr 16);
 x:=x or (x shr 32);
 x:=x shr 1;
 dec(x,(x shr 1) and $5555555555555555);
 x:=((x shr 2) and $3333333333333333)+(x and $3333333333333333);
 x:=((x shr 4)+x) and $0f0f0f0f0f0f0f0f;
 inc(x,x shr 8);
 inc(x,x shr 16);
 inc(x,x shr 32);
 result:=x and $7f;
end;
{$ifend}

{ TPasLLMHashMap }

constructor TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.TEntityEnumerator.Create(const aHashMap:TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>);
begin
 fHashMap:=aHashMap;
 fIndex:=-1;
end;

function TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.TEntityEnumerator.GetCurrent:TEntity;
begin
 result:=fHashMap.fEntities[fIndex];
end;

// Advance to the next occupied slot in the hash table.
function TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.TEntityEnumerator.MoveNext:boolean;
begin

 repeat

  inc(fIndex);

  if fIndex<fHashMap.fSize then begin
   if fHashMap.fEntities[fIndex].State=TEntity.Used then begin
    result:=true;
    exit;
   end;
  end else begin
   break;
  end;

 until false;
 result:=false;

end;

constructor TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.TKeyEnumerator.Create(const aHashMap:TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>);
begin
 fHashMap:=aHashMap;
 fIndex:=-1;
end;

function TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.TKeyEnumerator.GetCurrent:TPasLLMHashMapKey;
begin
 result:=fHashMap.fEntities[fIndex].Key;
end;

// Advance to the next occupied slot in the hash table.
function TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.TKeyEnumerator.MoveNext:boolean;
begin

 repeat

  inc(fIndex);

  if fIndex<fHashMap.fSize then begin
   if fHashMap.fEntities[fIndex].State=TEntity.Used then begin
    result:=true;
    exit;
   end;
  end else begin
   break;
  end;

 until false;
 result:=false;

end;

constructor TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.TPasLLMHashMapValueEnumerator.Create(const aHashMap:TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>);
begin
 fHashMap:=aHashMap;
 fIndex:=-1;
end;

function TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.TPasLLMHashMapValueEnumerator.GetCurrent:TPasLLMHashMapValue;
begin
 result:=fHashMap.fEntities[fIndex].Value;
end;

// Advance to the next occupied slot in the hash table.
function TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.TPasLLMHashMapValueEnumerator.MoveNext:boolean;
begin

 repeat

  inc(fIndex);

  if fIndex<fHashMap.fSize then begin
   if fHashMap.fEntities[fIndex].State=TEntity.Used then begin
    result:=true;
    exit;
   end;
  end else begin
   break;
  end;

 until false;
 result:=false;

end;

constructor TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.TEntitiesObject.Create(const aOwner:TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>);
begin
 inherited Create;
 fOwner:=aOwner;
end;

function TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.TEntitiesObject.GetEnumerator:TEntityEnumerator;
begin
 result:=TEntityEnumerator.Create(fOwner);
end;

constructor TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.TKeysObject.Create(const aOwner:TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>);
begin
 inherited Create;
 fOwner:=aOwner;
end;

function TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.TKeysObject.GetEnumerator:TKeyEnumerator;
begin
 result:=TKeyEnumerator.Create(fOwner);
end;

constructor TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.TValuesObject.Create(const aOwner:TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>);
begin
 inherited Create;
 fOwner:=aOwner;
end;

function TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.TValuesObject.GetEnumerator:TPasLLMHashMapValueEnumerator;
begin
 result:=TPasLLMHashMapValueEnumerator.Create(fOwner);
end;

function TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.TValuesObject.GetValue(const aKey:TPasLLMHashMapKey):TPasLLMHashMapValue;
begin
 result:=fOwner.GetValue(aKey);
end;

procedure TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.TValuesObject.SetValue(const aKey:TPasLLMHashMapKey;const aValue:TPasLLMHashMapValue);
begin
 fOwner.SetValue(aKey,aValue);
end;

constructor TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.Create(const aDefaultValue:TPasLLMHashMapValue);
begin
 inherited Create;
 fSize:=0;
 fLogSize:=0;
 fCountNonEmptyEntites:=0;
 fCountDeletedEntites:=0;
 fEntities:=nil;
 fDefaultValue:=aDefaultValue;
 fCanShrink:=true;
 fEntitiesObject:=TEntitiesObject.Create(self);
 fKeysObject:=TKeysObject.Create(self);
 fValuesObject:=TValuesObject.Create(self);
 Resize;
end;

// Finalize stored keys and values before releasing the table views.
destructor TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.Destroy;
var Index:TPasLLMSizeInt;
begin

 Clear;

 for Index:=0 to length(fEntities)-1 do begin
  Finalize(fEntities[Index].Key);
  Finalize(fEntities[Index].Value);
 end;

 fEntities:=nil;
 FreeAndNil(fEntitiesObject);
 FreeAndNil(fKeysObject);
 FreeAndNil(fValuesObject);
 inherited Destroy;

end;

// Clear occupied entries and reset the table's occupancy state.
procedure TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.Clear(const aCanFree:Boolean);
var Index:TPasLLMSizeInt;
begin

 for Index:=0 to length(fEntities)-1 do begin
  Finalize(fEntities[Index].Key);
  Finalize(fEntities[Index].Value);
 end;

 fCountNonEmptyEntites:=0;
 fCountDeletedEntites:=0;

 if fCanShrink and aCanFree then begin
  fSize:=0;
  fLogSize:=0;
  fEntities:=nil;
  Resize;
 end else begin
  for Index:=0 to length(fEntities)-1 do begin
   fEntities[Index].State:=TEntity.Empty;
  end;
 end;

end;

// Compute the hash over the key bytes.
function TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.HashData(const aData:TPasLLMPointer;const aDataLength:TPasLLMUInt32):TPasLLMUInt32;
// xxHash32
const PRIME32_1=TPasLLMUInt32(2654435761);
      PRIME32_2=TPasLLMUInt32(2246822519);
      PRIME32_3=TPasLLMUInt32(3266489917);
      PRIME32_4=TPasLLMUInt32(668265263);
      PRIME32_5=TPasLLMUInt32(374761393);
      Seed=TPasLLMUInt32($1337c0d3);
      v1Initialization=TPasLLMUInt32(((TPasLLMUInt64(Seed)+PRIME32_1)+PRIME32_2) and $ffffffff);
      v2Initialization=TPasLLMUInt32(TPasLLMUInt64(TPasLLMUInt64(Seed)+TPasLLMUInt64(PRIME32_2)));
      v3Initialization=TPasLLMUInt32(TPasLLMUInt64(TPasLLMUInt64(Seed)+TPasLLMUInt64(0)));
      v4Initialization=TPasLLMUInt32((((TPasLLMUInt64(1) shl 32)+Seed)-PRIME32_1) and $ffffffff);
      HashInitialization=TPasLLMUInt32(TPasLLMUInt64(TPasLLMUInt64(Seed)+TPasLLMUInt64(PRIME32_5)));
var v1,v2,v3,v4:TPasLLMUInt32;
    p,e,Limit:PPasLLMUInt8;
begin

 p:=aData;

 if aDataLength>=16 then begin

  // Process sixteen bytes per round with four independent accumulators.
  v1:=v1Initialization;
  v2:=v2Initialization;
  v3:=v3Initialization;
  v4:=v4Initialization;
  e:=@PPasLLMUInt8Array(aData)^[aDataLength-16];

  repeat
{$if defined(fpc) or declared(ROLDWord)}
   v1:=ROLDWord(v1+(TPasLLMUInt32(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_2)),13)*TPasLLMUInt32(PRIME32_1);
{$else}
   inc(v1,TPasLLMUInt32(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_2));
   v1:=((v1 shl 13) or (v1 shr 19))*TPasLLMUInt32(PRIME32_1);
{$ifend}
   inc(p,SizeOf(TPasLLMUInt32));
{$if defined(fpc) or declared(ROLDWord)}
   v2:=ROLDWord(v2+(TPasLLMUInt32(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_2)),13)*TPasLLMUInt32(PRIME32_1);
{$else}
   inc(v2,TPasLLMUInt32(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_2));
   v2:=((v2 shl 13) or (v2 shr 19))*TPasLLMUInt32(PRIME32_1);
{$ifend}
   inc(p,SizeOf(TPasLLMUInt32));
{$if defined(fpc) or declared(ROLDWord)}
   v3:=ROLDWord(v3+(TPasLLMUInt32(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_2)),13)*TPasLLMUInt32(PRIME32_1);
{$else}
   inc(v3,TPasLLMUInt32(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_2));
   v3:=((v3 shl 13) or (v3 shr 19))*TPasLLMUInt32(PRIME32_1);
{$ifend}
   inc(p,SizeOf(TPasLLMUInt32));
{$if defined(fpc) or declared(ROLDWord)}
   v4:=ROLDWord(v4+(TPasLLMUInt32(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_2)),13)*TPasLLMUInt32(PRIME32_1);
{$else}
   inc(v4,TPasLLMUInt32(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_2));
   v4:=((v4 shl 13) or (v4 shr 19))*TPasLLMUInt32(PRIME32_1);
{$ifend}
   inc(p,SizeOf(TPasLLMUInt32));
  until {%H-}TPasLLMPtrUInt(p)>{%H-}TPasLLMPtrUInt(e);
{$if defined(fpc) or declared(ROLDWord)}
  result:=((ROLDWord(v1,1)+ROLDWord(v2,7))+ROLDWord(v3,12))+ROLDWord(v4,18);
{$else}
  result:=((((v1 shl 1) or (v1 shr 31))+
          ((v2 shl 7) or (v2 shr 25)))+
          ((v3 shl 12) or (v3 shr 20)))+
          ((v4 shl 18) or (v4 shr 14));
{$ifend}

 end else begin
  result:=HashInitialization;
 end;

 inc(result,aDataLength);
 e:=@PPasLLMUInt8Array(aData)^[aDataLength];

 while ({%H-}TPasLLMPtrUInt(p)+SizeOf(TPasLLMUInt32))<={%H-}TPasLLMPtrUInt(e) do begin
{$if defined(fpc) or declared(ROLDWord)}
  result:=ROLDWord(result+(TPasLLMUInt32(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_3)),17)*TPasLLMUInt32(PRIME32_4);
{$else}
  inc(result,TPasLLMUInt32(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_3));
  result:=((result shl 17) or (result shr 15))*TPasLLMUInt32(PRIME32_4);
{$ifend}
  inc(p,SizeOf(TPasLLMUInt32));
 end;

 while {%H-}TPasLLMPtrUInt(p)<{%H-}TPasLLMPtrUInt(e) do begin
{$if defined(fpc) or declared(ROLDWord)}
  result:=ROLDWord(result+(TPasLLMUInt8(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_5)),11)*TPasLLMUInt32(PRIME32_1);
{$else}
  inc(result,TPasLLMUInt8(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_5));
  result:=((result shl 11) or (result shr 21))*TPasLLMUInt32(PRIME32_1);
{$ifend}
  inc(p,SizeOf(TPasLLMUInt8));
 end;

 result:=(result xor (result shr 15))*TPasLLMUInt32(PRIME32_2);
 result:=(result xor (result shr 13))*TPasLLMUInt32(PRIME32_3);
 result:=result xor (result shr 16);

end;

// Compute the lookup hash from the key's byte representation.
function TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.HashKey(const aKey:TPasLLMHashMapKey):TPasLLMUInt32;
var p:TPasLLMUInt64;
begin

 // We're hoping here that the compiler is here so smart, so that the compiler optimizes the
 // unused if-branches away
{$ifndef ExtraStringHashMap}
 if (SizeOf(TPasLLMHashMapKey)=SizeOf(AnsiString)) and
    (TypeInfo(TPasLLMHashMapKey)=TypeInfo(AnsiString)) then begin
  result:=HashData(PPasLLMUInt8(@AnsiString(TPasLLMPointer(@aKey)^)[1]),length(AnsiString(TPasLLMPointer(@aKey)^))*SizeOf(AnsiChar));
 end else if (SizeOf(TPasLLMHashMapKey)=SizeOf(UTF8String)) and
             (TypeInfo(TPasLLMHashMapKey)=TypeInfo(UTF8String)) then begin
  result:=HashData(PPasLLMUInt8(@UTF8String(TPasLLMPointer(@aKey)^)[1]),length(UTF8String(TPasLLMPointer(@aKey)^))*SizeOf(AnsiChar));
 end else if (SizeOf(TPasLLMHashMapKey)=SizeOf(RawByteString)) and
             (TypeInfo(TPasLLMHashMapKey)=TypeInfo(RawByteString)) then begin
  result:=HashData(PPasLLMUInt8(@RawByteString(TPasLLMPointer(@aKey)^)[1]),length(RawByteString(TPasLLMPointer(@aKey)^))*SizeOf(AnsiChar));
 end else if (SizeOf(TPasLLMHashMapKey)=SizeOf(WideString)) and
             (TypeInfo(TPasLLMHashMapKey)=TypeInfo(WideString)) then begin
  result:=HashData(PPasLLMUInt8(@WideString(TPasLLMPointer(@aKey)^)[1]),length(WideString(TPasLLMPointer(@aKey)^))*SizeOf(WideChar));
 end else if (SizeOf(TPasLLMHashMapKey)=SizeOf(UnicodeString)) and
             (TypeInfo(TPasLLMHashMapKey)=TypeInfo(UnicodeString)) then begin
  result:=HashData(PPasLLMUInt8(@UnicodeString(TPasLLMPointer(@aKey)^)[1]),length(UnicodeString(TPasLLMPointer(@aKey)^))*SizeOf(WideChar));
 end else if (SizeOf(TPasLLMHashMapKey)=SizeOf(String)) and
             (TypeInfo(TPasLLMHashMapKey)=TypeInfo(String)) then begin
  result:=HashData(PPasLLMUInt8(@String(TPasLLMPointer(@aKey)^)[1]),length(String(TPasLLMPointer(@aKey)^))*SizeOf(Char));
{end else if TypeInfo(TPasLLMHashMapKey)=TypeInfo(TPasLLMUUID) then begin
  result:=(TPasLLMUUID(TPasLLMPointer(@aKey)^).UInt32s[0]*73856093) xor
          (TPasLLMUUID(TPasLLMPointer(@aKey)^).UInt32s[1]*19349669) xor
          (TPasLLMUUID(TPasLLMPointer(@aKey)^).UInt32s[2]*83492791) xor
          (TPasLLMUUID(TPasLLMPointer(@aKey)^).UInt32s[3]*50331653);}
 end else{$endif}begin
  case SizeOf(TPasLLMHashMapKey) of
   SizeOf(UInt16):begin

    // 16-bit big => use 16-bit integer-rehashing
    result:=TPasLLMUInt16(TPasLLMPointer(@aKey)^);
    result:=(result or (((not result) and $ffff) shl 16));
    dec(result,result shl 6);
    result:=result xor (result shr 17);
    dec(result,result shl 9);
    result:=result xor (result shl 4);
    dec(result,result shl 3);
    result:=result xor (result shl 10);
    result:=result xor (result shr 15);
   end;
   SizeOf(TPasLLMUInt32):begin

    // 32-bit big => use 32-bit integer-rehashing
    result:=TPasLLMUInt32(TPasLLMPointer(@aKey)^);
    dec(result,result shl 6);
    result:=result xor (result shr 17);
    dec(result,result shl 9);
    result:=result xor (result shl 4);
    dec(result,result shl 3);
    result:=result xor (result shl 10);
    result:=result xor (result shr 15);
   end;
   SizeOf(TPasLLMUInt64):begin

    // 64-bit big => use 64-bit to 32-bit integer-rehashing
    p:=TPasLLMUInt64(TPasLLMPointer(@aKey)^);
    p:=(not p)+(p shl 18); // p:=((p shl 18)-p-)1;
    p:=p xor (p shr 31);
    p:=p*21; // p:=(p+(p shl 2))+(p shl 4);
    p:=p xor (p shr 11);
    p:=p+(p shl 6);
    result:=TPasLLMUInt32(TPasLLMPtrUInt(p xor (p shr 22)));
   end;
{  SizeOf(TPasLLMHashMapUInt128):begin
    // 128-bit
   result:=(TPasLLMUUID(TPasLLMPointer(@aKey)^).UInt32s[0]*73856093) xor
           (TPasLLMUUID(TPasLLMPointer(@aKey)^).UInt32s[1]*19349669) xor
           (TPasLLMUUID(TPasLLMPointer(@aKey)^).UInt32s[2]*83492791) xor
           (TPasLLMUUID(TPasLLMPointer(@aKey)^).UInt32s[3]*50331653);
   end;}
   else begin
    result:=HashData(PPasLLMUInt8(TPasLLMPointer(@aKey)),SizeOf(TPasLLMHashMapKey));
   end;
  end;
 end;
{$if defined(CPU386) or defined(CPUAMD64)}
 // Special case: The hash value may be never zero
 result:=result or (-TPasLLMUInt32(ord(result=0) and 1));
{$else}
 if result=0 then begin

  // Special case: The hash value may be never zero
  result:=$ffffffff;
 end;
{$ifend}

end;

// Compare keys using their stored representation.
function TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.CompareKey(const aKeyA,aKeyB:TPasLLMHashMapKey):boolean;
var Index:TPasLLMInt32;
    pA,pB:PPasLLMUInt8Array;
begin

 // We're hoping also here that the compiler is here so smart, so that the compiler optimizes the
 // unused if-branches away
{$ifndef ExtraStringHashMap}
 if (SizeOf(TPasLLMHashMapKey)=SizeOf(AnsiString)) and
    (TypeInfo(TPasLLMHashMapKey)=TypeInfo(AnsiString)) then begin
  result:=AnsiString(TPasLLMPointer(@aKeyA)^)=AnsiString(TPasLLMPointer(@aKeyB)^);
 end else if (SizeOf(TPasLLMHashMapKey)=SizeOf(UTF8String)) and
             (TypeInfo(TPasLLMHashMapKey)=TypeInfo(UTF8String)) then begin
  result:=UTF8String(TPasLLMPointer(@aKeyA)^)=UTF8String(TPasLLMPointer(@aKeyB)^);
 end else if (SizeOf(TPasLLMHashMapKey)=SizeOf(RawByteString)) and
             (TypeInfo(TPasLLMHashMapKey)=TypeInfo(RawByteString)) then begin
  result:=RawByteString(TPasLLMPointer(@aKeyA)^)=RawByteString(TPasLLMPointer(@aKeyB)^);
 end else if (SizeOf(TPasLLMHashMapKey)=SizeOf(WideString)) and
             (TypeInfo(TPasLLMHashMapKey)=TypeInfo(WideString)) then begin
  result:=WideString(TPasLLMPointer(@aKeyA)^)=WideString(TPasLLMPointer(@aKeyB)^);
 end else if (SizeOf(TPasLLMHashMapKey)=SizeOf(UnicodeString)) and
             (TypeInfo(TPasLLMHashMapKey)=TypeInfo(UnicodeString)) then begin
  result:=UnicodeString(TPasLLMPointer(@aKeyA)^)=UnicodeString(TPasLLMPointer(@aKeyB)^);
 end else if (SizeOf(TPasLLMHashMapKey)=SizeOf(String)) and
             (TypeInfo(TPasLLMHashMapKey)=TypeInfo(String)) then begin
  result:=String(TPasLLMPointer(@aKeyA)^)=String(TPasLLMPointer(@aKeyB)^);
 end else{$endif}begin
  case SizeOf(TPasLLMHashMapKey) of
   SizeOf(TPasLLMUInt8):begin
    result:=UInt8(TPasLLMPointer(@aKeyA)^)=UInt8(TPasLLMPointer(@aKeyB)^);
   end;
   SizeOf(TPasLLMUInt16):begin
    result:=UInt16(TPasLLMPointer(@aKeyA)^)=UInt16(TPasLLMPointer(@aKeyB)^);
   end;
   SizeOf(TPasLLMUInt32):begin
    result:=TPasLLMUInt32(TPasLLMPointer(@aKeyA)^)=TPasLLMUInt32(TPasLLMPointer(@aKeyB)^);
   end;
   SizeOf(TPasLLMUInt64):begin
    result:=TPasLLMUInt64(TPasLLMPointer(@aKeyA)^)=TPasLLMUInt64(TPasLLMPointer(@aKeyB)^);
   end;
{$ifdef fpc}
   SizeOf(TPasLLMHashMapUInt128):begin
    result:=(TPasLLMHashMapUInt128(TPasLLMPointer(@aKeyA)^)[0]=TPasLLMHashMapUInt128(TPasLLMPointer(@aKeyB)^)[0]) and
            (TPasLLMHashMapUInt128(TPasLLMPointer(@aKeyA)^)[1]=TPasLLMHashMapUInt128(TPasLLMPointer(@aKeyB)^)[1]);
   end;
{$endif}
   else begin
    Index:=0;
    pA:=@aKeyA;
    pB:=@aKeyB;

    while (Index+SizeOf(TPasLLMUInt32))<SizeOf(TPasLLMHashMapKey) do begin
     if TPasLLMUInt32(TPasLLMPointer(@pA^[Index])^)<>TPasLLMUInt32(TPasLLMPointer(@pB^[Index])^) then begin
      result:=false;
      exit;
     end;

     inc(Index,SizeOf(TPasLLMUInt32));
    end;

    while (Index+SizeOf(UInt8))<SizeOf(TPasLLMHashMapKey) do begin
     if UInt8(TPasLLMPointer(@pA^[Index])^)<>UInt8(TPasLLMPointer(@pB^[Index])^) then begin
      result:=false;
      exit;
     end;

     inc(Index,SizeOf(UInt8));
    end;

    result:=true;
   end;
  end;
 end;

end;

// Probe the table for an occupied entry matching the key.
function TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.FindEntity(const aKey:TPasLLMHashMapKey):PEntity;
var Index,HashCode,Mask,Step,Start:TPasLLMSizeUInt;
begin

 HashCode:=HashKey(aKey);
 Mask:=(2 shl fLogSize)-1;
 Step:=((HashCode shl 1)+1) and Mask;
 Index:=HashCode shr (32-fLogSize);
 Start:=Index;

 repeat

  result:=@fEntities[Index];

  if (result^.State=TEntity.Empty) or ((result^.State=TEntity.Used) and CompareKey(result^.Key,aKey)) then begin
   exit;
  end;

  Index:=(Index+Step) and Mask;

 until Index=Start;
 result:=nil;

end;

// Find an existing entry or a slot that can accept the key.
function TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.FindEntityForAdd(const aKey:TPasLLMHashMapKey):PEntity;
var Index,HashCode,Mask,Step,Start:TPasLLMSizeUInt;
    DeletedEntity:PEntity;
begin

 HashCode:=HashKey(aKey);
 Mask:=(2 shl fLogSize)-1;
 Step:=((HashCode shl 1)+1) and Mask;
 Index:=HashCode shr (32-fLogSize);
 DeletedEntity:=nil;
 Start:=Index;

 repeat

  result:=@fEntities[Index];

  case result^.State of
   TEntity.Empty:begin
    if assigned(DeletedEntity) then begin
     result:=DeletedEntity;
    end;

    exit;
   end;
   TEntity.Deleted:begin
    if not assigned(DeletedEntity) then begin
     DeletedEntity:=result;
    end;
   end;
   else {TEntity.Used:}begin
    if CompareKey(result^.Key,aKey) then begin
     exit;
    end;
   end;
  end;

  Index:=(Index+Step) and Mask;

 until Index=Start;
 result:=DeletedEntity;

end;

// Rehash the entries into a larger backing table.
procedure TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.Resize;
var Index:TPasLLMSizeInt;
    OldEntities:TEntities;
    OldEntity:PEntity;
begin

 fLogSize:={$ifdef cpu64}IntLog264{$else}IntLog2{$endif}(fCountNonEmptyEntites)+1;

 fSize:=2 shl fLogSize;

 fCountNonEmptyEntites:=0;

 fCountDeletedEntites:=0;

 OldEntities:=fEntities;

 fEntities:=nil;
 SetLength(fEntities,fSize);

 for Index:=0 to length(fEntities)-1 do begin
  fEntities[Index].State:=TEntity.Empty;
 end;

 if length(OldEntities)>0 then begin
  try
   for Index:=0 to length(OldEntities)-1 do begin
    OldEntity:=@OldEntities[Index];

    if OldEntity^.State=TEntity.Used then begin
     Add(OldEntity^.Key,OldEntity^.Value);
    end;
{   Finalize(OldEntity^.Key);
    Finalize(OldEntity^.Value);}
   end;
  finally
   OldEntities:=nil;
  end;
 end;

end;

// Insert the key and value into the hash table.
function TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.Add(const aKey:TPasLLMHashMapKey;const aValue:TPasLLMHashMapValue):PEntity;
begin

 repeat

  while fCountNonEmptyEntites>=(1 shl fLogSize) do begin
   Resize;
  end;

  result:=FindEntityForAdd(aKey);

  if assigned(result) then begin

   case result^.State of
    TEntity.Empty:begin
     inc(fCountNonEmptyEntites);
    end;
    TEntity.Deleted:begin
     dec(fCountDeletedEntites);
    end;
    else begin
    end;
   end;

   result^.State:=TEntity.Used;
   result^.Key:=aKey;
   result^.Value:=aValue;
   break;

  end else begin
   Resize;
  end;

 until false;

end;

// Find the entry for a key and optionally insert a missing entry.
function TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.Get(const aKey:TPasLLMHashMapKey;const aCreateIfNotExist:boolean):PEntity;
var Value:TPasLLMHashMapValue;
begin

 result:=FindEntity(aKey);

 if assigned(result) then begin
  case result^.State of
   TEntity.Used:begin
   end;
   else {TEntity.Empty,TEntity.Deleted:}begin
    if aCreateIfNotExist then begin
     Initialize(Value);
     result:=Add(aKey,Value);
    end else begin
     result:=nil;
    end;
   end;
  end;
 end;

end;

// Return the stored value when the key is present.
function TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.TryGet(const aKey:TPasLLMHashMapKey;out aValue:TPasLLMHashMapValue):boolean;
var Entity:PEntity;
begin

 Entity:=FindEntity(aKey);

 if assigned(Entity) then begin

  result:=Entity^.State=TEntity.Used;

  if result then begin
   aValue:=Entity^.Value;
  end else begin
   Initialize(aValue);
  end;

 end else begin
  result:=false;
 end;

end;

function TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.ExistKey(const aKey:TPasLLMHashMapKey):boolean;
var Entity:PEntity;
begin
 Entity:=FindEntity(aKey);
 if assigned(Entity) then begin
  result:=Entity^.State=TEntity.Used;
 end else begin
  result:=false;
 end;
end;

// Remove the matching entry and update occupancy.
function TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.Delete(const aKey:TPasLLMHashMapKey):boolean;
var Entity:PEntity;
begin

 Entity:=FindEntity(aKey);
 result:=Entity^.State=TEntity.Used;

 if result then begin

  Entity^.State:=TEntity.Deleted;
  Finalize(Entity^.Key);
  Finalize(Entity^.Value);
  inc(fCountDeletedEntites);

  if (fCanShrink and (fSize>=8)) and (fCountDeletedEntites>=((fSize+3) shr 2)) then begin
   dec(fCountNonEmptyEntites,fCountDeletedEntites);
   Resize;
  end;

 end;

end;

function TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.GetValue(const aKey:TPasLLMHashMapKey):TPasLLMHashMapValue;
var Entity:PEntity;
begin
 Entity:=FindEntity(aKey);
 if assigned(Entity) and (Entity^.State=TEntity.Used) then begin
  result:=Entity^.Value;
 end else begin
  result:=fDefaultValue;
 end;
end;

procedure TPasLLMHashMap<TPasLLMHashMapKey,TPasLLMHashMapValue>.SetValue(const aKey:TPasLLMHashMapKey;const aValue:TPasLLMHashMapValue);
begin
 Add(aKey,aValue);
end;

{ TPasLLMStringHashMap<TPasLLMHashMapValue>.TEntityEnumerator }

constructor TPasLLMStringHashMap<TPasLLMHashMapValue>.TEntityEnumerator.Create(const aHashMap:TPasLLMStringHashMap<TPasLLMHashMapValue>);
begin
 fHashMap:=aHashMap;
 fIndex:=-1;
end;

function TPasLLMStringHashMap<TPasLLMHashMapValue>.TEntityEnumerator.GetCurrent:TEntity;
begin
 result:=fHashMap.fEntities[fIndex];
end;

// Advance to the next occupied slot in the hash table.
function TPasLLMStringHashMap<TPasLLMHashMapValue>.TEntityEnumerator.MoveNext:boolean;
begin

 repeat

  inc(fIndex);

  if fIndex<fHashMap.fSize then begin
   if fHashMap.fEntities[fIndex].State=TEntity.Used then begin
    result:=true;
    exit;
   end;
  end else begin
   break;
  end;

 until false;
 result:=false;

end;

{ TPasLLMStringHashMap<TPasLLMHashMapValue>.TKeyEnumerator }

constructor TPasLLMStringHashMap<TPasLLMHashMapValue>.TKeyEnumerator.Create(const aHashMap:TPasLLMStringHashMap<TPasLLMHashMapValue>);
begin
 fHashMap:=aHashMap;
 fIndex:=-1;
end;

function TPasLLMStringHashMap<TPasLLMHashMapValue>.TKeyEnumerator.GetCurrent:TPasLLMHashMapKey;
begin
 result:=fHashMap.fEntities[fIndex].Key;
end;

// Advance to the next occupied slot in the hash table.
function TPasLLMStringHashMap<TPasLLMHashMapValue>.TKeyEnumerator.MoveNext:boolean;
begin

 repeat

  inc(fIndex);

  if fIndex<fHashMap.fSize then begin
   if fHashMap.fEntities[fIndex].State=TEntity.Used then begin
    result:=true;
    exit;
   end;
  end else begin
   break;
  end;

 until false;
 result:=false;

end;

{ TPasLLMStringHashMap<TPasLLMHashMapValue>.THashMapValueEnumerator }

constructor TPasLLMStringHashMap<TPasLLMHashMapValue>.THashMapValueEnumerator.Create(const aHashMap:TPasLLMStringHashMap<TPasLLMHashMapValue>);
begin
 fHashMap:=aHashMap;
 fIndex:=-1;
end;

function TPasLLMStringHashMap<TPasLLMHashMapValue>.THashMapValueEnumerator.GetCurrent:TPasLLMHashMapValue;
begin
 result:=fHashMap.fEntities[fIndex].Value;
end;

// Advance to the next occupied slot in the hash table.
function TPasLLMStringHashMap<TPasLLMHashMapValue>.THashMapValueEnumerator.MoveNext:boolean;
begin

 repeat

  inc(fIndex);

  if fIndex<fHashMap.fSize then begin
   if fHashMap.fEntities[fIndex].State=TEntity.Used then begin
    result:=true;
    exit;
   end;
  end else begin
   break;
  end;

 until false;
 result:=false;

end;

{ TPasLLMStringHashMap<TPasLLMHashMapValue>.TEntitiesObject }

constructor TPasLLMStringHashMap<TPasLLMHashMapValue>.TEntitiesObject.Create(const aOwner:TPasLLMStringHashMap<TPasLLMHashMapValue>);
begin
 inherited Create;
 fOwner:=aOwner;
end;

function TPasLLMStringHashMap<TPasLLMHashMapValue>.TEntitiesObject.GetEnumerator:TEntityEnumerator;
begin
 result:=TEntityEnumerator.Create(fOwner);
end;

{ TPasLLMStringHashMap<TPasLLMHashMapValue>.TKeysObject }

constructor TPasLLMStringHashMap<TPasLLMHashMapValue>.TKeysObject.Create(const aOwner:TPasLLMStringHashMap<TPasLLMHashMapValue>);
begin
 inherited Create;
 fOwner:=aOwner;
end;

function TPasLLMStringHashMap<TPasLLMHashMapValue>.TKeysObject.GetEnumerator:TKeyEnumerator;
begin
 result:=TKeyEnumerator.Create(fOwner);
end;

{ TPasLLMStringHashMap<TPasLLMHashMapValue>.TValuesObject }

constructor TPasLLMStringHashMap<TPasLLMHashMapValue>.TValuesObject.Create(const aOwner:TPasLLMStringHashMap<TPasLLMHashMapValue>);
begin
 inherited Create;
 fOwner:=aOwner;
end;

function TPasLLMStringHashMap<TPasLLMHashMapValue>.TValuesObject.GetEnumerator:THashMapValueEnumerator;
begin
 result:=THashMapValueEnumerator.Create(fOwner);
end;

function TPasLLMStringHashMap<TPasLLMHashMapValue>.TValuesObject.GetValue(const aKey:TPasLLMHashMapKey):TPasLLMHashMapValue;
begin
 result:=fOwner.GetValue(aKey);
end;

procedure TPasLLMStringHashMap<TPasLLMHashMapValue>.TValuesObject.SetValue(const aKey:TPasLLMHashMapKey;const aValue:TPasLLMHashMapValue);
begin
 fOwner.SetValue(aKey,aValue);
end;

{ TPasLLMStringHashMap<TPasLLMHashMapValue> }

constructor TPasLLMStringHashMap<TPasLLMHashMapValue>.Create(const aDefaultValue:TPasLLMHashMapValue);
begin
 inherited Create;
 fSize:=0;
 fLogSize:=0;
 fCountNonEmptyEntites:=0;
 fCountDeletedEntites:=0;
 fEntities:=nil;
 fDefaultValue:=aDefaultValue;
 fCanShrink:=true;
 fEntitiesObject:=TEntitiesObject.Create(self);
 fKeysObject:=TKeysObject.Create(self);
 fValuesObject:=TValuesObject.Create(self);
 Resize;
end;

// Finalize stored string keys and values before releasing the table views.
destructor TPasLLMStringHashMap<TPasLLMHashMapValue>.Destroy;
var Index:TPasLLMSizeInt;
begin

 Clear;

 for Index:=0 to length(fEntities)-1 do begin
  Finalize(fEntities[Index].Key);
  Finalize(fEntities[Index].Value);
 end;

 fEntities:=nil;
 FreeAndNil(fEntitiesObject);
 FreeAndNil(fKeysObject);
 FreeAndNil(fValuesObject);
 inherited Destroy;

end;

// Clear occupied entries and reset the table's occupancy state.
procedure TPasLLMStringHashMap<TPasLLMHashMapValue>.Clear(const aCanFree:Boolean);
var Index:TPasLLMSizeInt;
begin

 for Index:=0 to length(fEntities)-1 do begin
  Finalize(fEntities[Index].Key);
  Finalize(fEntities[Index].Value);
 end;

 fCountNonEmptyEntites:=0;
 fCountDeletedEntites:=0;

 if fCanShrink and aCanFree then begin
  fSize:=0;
  fLogSize:=0;
  fEntities:=nil;
  Resize;
 end else begin
  for Index:=0 to length(fEntities)-1 do begin
   fEntities[Index].State:=TEntity.Empty;
  end;
 end;

end;

// Compute the lookup hash from the key's byte representation.
function TPasLLMStringHashMap<TPasLLMHashMapValue>.HashKey(const aKey:TPasLLMHashMapKey):TPasLLMUInt32;
// xxHash32
const PRIME32_1=TPasLLMUInt32(2654435761);
      PRIME32_2=TPasLLMUInt32(2246822519);
      PRIME32_3=TPasLLMUInt32(3266489917);
      PRIME32_4=TPasLLMUInt32(668265263);
      PRIME32_5=TPasLLMUInt32(374761393);
      Seed=TPasLLMUInt32($1337c0d3);
      v1Initialization=TPasLLMUInt32(((TPasLLMUInt64(Seed)+PRIME32_1)+PRIME32_2) and $ffffffff);
      v2Initialization=TPasLLMUInt32(TPasLLMUInt64(TPasLLMUInt64(Seed)+TPasLLMUInt64(PRIME32_2)));
      v3Initialization=TPasLLMUInt32(TPasLLMUInt64(TPasLLMUInt64(Seed)+TPasLLMUInt64(0)));
      v4Initialization=TPasLLMUInt32((((TPasLLMUInt64(1) shl 32)+Seed)-PRIME32_1) and $ffffffff);
      HashInitialization=TPasLLMUInt32(TPasLLMUInt64(TPasLLMUInt64(Seed)+TPasLLMUInt64(PRIME32_5)));
var v1,v2,v3,v4,DataLength:TPasLLMUInt32;
    p,e{,Limit}:PPasLLMUInt8;
begin

 p:=TPasLLMPointer(@aKey[1]);
 DataLength:=length(aKey)*SizeOf(aKey[1]);

 if DataLength>=16 then begin

  // Process sixteen bytes per round with four independent accumulators.
  v1:=v1Initialization;
  v2:=v2Initialization;
  v3:=v3Initialization;
  v4:=v4Initialization;
  e:=@PPasLLMUInt8Array(TPasLLMPointer(@aKey[1]))^[DataLength-16];

  repeat
{$if defined(fpc) or declared(ROLDWord)}
   v1:=ROLDWord(v1+(TPasLLMUInt32(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_2)),13)*TPasLLMUInt32(PRIME32_1);
{$else}
   inc(v1,TPasLLMUInt32(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_2));
   v1:=((v1 shl 13) or (v1 shr 19))*TPasLLMUInt32(PRIME32_1);
{$ifend}
   inc(p,SizeOf(TPasLLMUInt32));
{$if defined(fpc) or declared(ROLDWord)}
   v2:=ROLDWord(v2+(TPasLLMUInt32(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_2)),13)*TPasLLMUInt32(PRIME32_1);
{$else}
   inc(v2,TPasLLMUInt32(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_2));
   v2:=((v2 shl 13) or (v2 shr 19))*TPasLLMUInt32(PRIME32_1);
{$ifend}
   inc(p,SizeOf(TPasLLMUInt32));
{$if defined(fpc) or declared(ROLDWord)}
   v3:=ROLDWord(v3+(TPasLLMUInt32(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_2)),13)*TPasLLMUInt32(PRIME32_1);
{$else}
   inc(v3,TPasLLMUInt32(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_2));
   v3:=((v3 shl 13) or (v3 shr 19))*TPasLLMUInt32(PRIME32_1);
{$ifend}
   inc(p,SizeOf(TPasLLMUInt32));
{$if defined(fpc) or declared(ROLDWord)}
   v4:=ROLDWord(v4+(TPasLLMUInt32(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_2)),13)*TPasLLMUInt32(PRIME32_1);
{$else}
   inc(v4,TPasLLMUInt32(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_2));
   v4:=((v4 shl 13) or (v4 shr 19))*TPasLLMUInt32(PRIME32_1);
{$ifend}
   inc(p,SizeOf(TPasLLMUInt32));
  until {%H-}TPasLLMPtrUInt(p)>{%H-}TPasLLMPtrUInt(e);
{$if defined(fpc) or declared(ROLDWord)}
  result:=((ROLDWord(v1,1)+ROLDWord(v2,7))+ROLDWord(v3,12))+ROLDWord(v4,18);
{$else}
  result:=((((v1 shl 1) or (v1 shr 31))+
          ((v2 shl 7) or (v2 shr 25)))+
          ((v3 shl 12) or (v3 shr 20)))+
          ((v4 shl 18) or (v4 shr 14));
{$ifend}

 end else begin
  result:=HashInitialization;
 end;

 inc(result,DataLength);
 e:=@PPasLLMUInt8Array(TPasLLMPointer(@aKey[1]))^[DataLength];

 while ({%H-}TPasLLMPtrUInt(p)+SizeOf(TPasLLMUInt32))<={%H-}TPasLLMPtrUInt(e) do begin
{$if defined(fpc) or declared(ROLDWord)}
  result:=ROLDWord(result+(TPasLLMUInt32(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_3)),17)*TPasLLMUInt32(PRIME32_4);
{$else}
  inc(result,TPasLLMUInt32(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_3));
  result:=((result shl 17) or (result shr 15))*TPasLLMUInt32(PRIME32_4);
{$ifend}
  inc(p,SizeOf(TPasLLMUInt32));
 end;

 while {%H-}TPasLLMPtrUInt(p)<{%H-}TPasLLMPtrUInt(e) do begin
{$if defined(fpc) or declared(ROLDWord)}
  result:=ROLDWord(result+(TPasLLMUInt8(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_5)),11)*TPasLLMUInt32(PRIME32_1);
{$else}
  inc(result,TPasLLMUInt8(TPasLLMPointer(p)^)*TPasLLMUInt32(PRIME32_5));
  result:=((result shl 11) or (result shr 21))*TPasLLMUInt32(PRIME32_1);
{$ifend}
  inc(p,SizeOf(TPasLLMUInt8));
 end;

 result:=(result xor (result shr 15))*TPasLLMUInt32(PRIME32_2);
 result:=(result xor (result shr 13))*TPasLLMUInt32(PRIME32_3);
 result:=result xor (result shr 16);
{$if defined(CPU386) or defined(CPUAMD64)}
 // Special case: The hash value may be never zero
 result:=result or (-TPasLLMUInt32(ord(result=0) and 1));
{$else}
 if result=0 then begin

  // Special case: The hash value may be never zero
  result:=$ffffffff;
 end;
{$ifend}

end;

// Probe the table for an occupied entry matching the key.
function TPasLLMStringHashMap<TPasLLMHashMapValue>.FindEntity(const aKey:TPasLLMHashMapKey):PEntity;
var Index,HashCode,Mask,Step,Start:TPasLLMSizeUInt;
begin

 HashCode:=HashKey(aKey);
 Mask:=(2 shl fLogSize)-1;
 Step:=((HashCode shl 1)+1) and Mask;
 Index:=HashCode shr (32-fLogSize);
 Start:=Index;

 repeat

  result:=@fEntities[Index];

  if (result^.State=TEntity.Empty) or ((result^.State=TEntity.Used) and (result^.Key=aKey)) then begin
   exit;
  end;

  Index:=(Index+Step) and Mask;

 until Index=Start;
 result:=nil;

end;

// Find an existing entry or a slot that can accept the key.
function TPasLLMStringHashMap<TPasLLMHashMapValue>.FindEntityForAdd(const aKey:TPasLLMHashMapKey):PEntity;
var Index,HashCode,Mask,Step,Start:TPasLLMSizeUInt;
    DeletedEntity:PEntity;
begin

 HashCode:=HashKey(aKey);
 Mask:=(2 shl fLogSize)-1;
 Step:=((HashCode shl 1)+1) and Mask;
 Index:=HashCode shr (32-fLogSize);
 DeletedEntity:=nil;
 Start:=Index;

 repeat

  result:=@fEntities[Index];

  case result^.State of
   TEntity.Empty:begin
    if assigned(DeletedEntity) then begin
     result:=DeletedEntity;
    end;

    exit;
   end;
   TEntity.Deleted:begin
    if not assigned(DeletedEntity) then begin
     DeletedEntity:=result;
    end;
   end;
   else {TEntity.Used:}begin
    if result^.Key=aKey then begin
     exit;
    end;
   end;
  end;

  Index:=(Index+Step) and Mask;

 until Index=Start;
 result:=DeletedEntity;

end;

// Rehash the entries into a larger backing table.
procedure TPasLLMStringHashMap<TPasLLMHashMapValue>.Resize;
var Index:TPasLLMSizeInt;
    OldEntities:TEntities;
    OldEntity:PEntity;
begin

 fLogSize:={$ifdef cpu64}IntLog264{$else}IntLog2{$endif}(fCountNonEmptyEntites)+1;

 fSize:=2 shl fLogSize;

 fCountNonEmptyEntites:=0;

 fCountDeletedEntites:=0;

 OldEntities:=fEntities;

 fEntities:=nil;
 SetLength(fEntities,fSize);

 for Index:=0 to length(fEntities)-1 do begin
  fEntities[Index].State:=TEntity.Empty;
 end;

 if length(OldEntities)>0 then begin
  try
   for Index:=0 to length(OldEntities)-1 do begin
    OldEntity:=@OldEntities[Index];

    if OldEntity^.State=TEntity.Used then begin
     Add(OldEntity^.Key,OldEntity^.Value);
    end;
{   Finalize(OldEntity^.Key);
    Finalize(OldEntity^.Value);}
   end;
  finally
   OldEntities:=nil;
  end;
 end;

end;

// Insert the key and value into the hash table.
function TPasLLMStringHashMap<TPasLLMHashMapValue>.Add(const aKey:TPasLLMHashMapKey;const aValue:TPasLLMHashMapValue):PEntity;
begin

 repeat

  while fCountNonEmptyEntites>=(1 shl fLogSize) do begin
   Resize;
  end;

  result:=FindEntityForAdd(aKey);

  if assigned(result) then begin

   case result^.State of
    TEntity.Empty:begin
     inc(fCountNonEmptyEntites);
    end;
    TEntity.Deleted:begin
     dec(fCountDeletedEntites);
    end;
    else begin
    end;
   end;

   result^.State:=TEntity.Used;
   result^.Key:=aKey;
   result^.Value:=aValue;
   break;

  end else begin
   Resize;
  end;

 until false;

end;

// Find the entry for a key and optionally insert a missing entry.
function TPasLLMStringHashMap<TPasLLMHashMapValue>.Get(const aKey:TPasLLMHashMapKey;const aCreateIfNotExist:boolean):PEntity;
var Value:TPasLLMHashMapValue;
begin

 result:=FindEntity(aKey);

 if assigned(result) then begin
  case result^.State of
   TEntity.Used:begin
   end;
   else {TEntity.Empty,TEntity.Deleted:}begin
    if aCreateIfNotExist then begin
     Initialize(Value);
     result:=Add(aKey,Value);
    end else begin
     result:=nil;
    end;
   end;
  end;
 end else begin
  result:=nil;
 end;

end;

// Return the stored value when the key is present.
function TPasLLMStringHashMap<TPasLLMHashMapValue>.TryGet(const aKey:TPasLLMHashMapKey;out aValue:TPasLLMHashMapValue):boolean;
var Entity:PEntity;
begin

 Entity:=FindEntity(aKey);

 if assigned(Entity) then begin

  result:=Entity^.State=TEntity.Used;

  if result then begin
   aValue:=Entity^.Value;
  end else begin
   Initialize(aValue);
  end;

 end else begin
  result:=false;
 end;

end;

function TPasLLMStringHashMap<TPasLLMHashMapValue>.ExistKey(const aKey:TPasLLMHashMapKey):boolean;
var Entity:PEntity;
begin
 Entity:=FindEntity(aKey);
 if assigned(Entity) then begin
  result:=Entity^.State=TEntity.Used;
 end else begin
  result:=false;
 end;
end;

// Remove the matching entry and update occupancy.
function TPasLLMStringHashMap<TPasLLMHashMapValue>.Delete(const aKey:TPasLLMHashMapKey):boolean;
var Entity:PEntity;
begin

 Entity:=FindEntity(aKey);

 if assigned(Entity) then begin

  result:=Entity^.State=TEntity.Used;

  if result then begin

   Entity^.State:=TEntity.Deleted;
   Finalize(Entity^.Key);
   Finalize(Entity^.Value);
   inc(fCountDeletedEntites);

   if (fCanShrink and (fSize>=8)) and (fCountDeletedEntites>=((fSize+3) shr 2)) then begin
    dec(fCountNonEmptyEntites,fCountDeletedEntites);
    Resize;
   end;

  end;

 end else begin
  result:=false;
 end;

end;

function TPasLLMStringHashMap<TPasLLMHashMapValue>.GetValue(const aKey:TPasLLMHashMapKey):TPasLLMHashMapValue;
var Entity:PEntity;
begin
 Entity:=FindEntity(aKey);
 if assigned(Entity) and (Entity^.State=TEntity.Used) then begin
  result:=Entity^.Value;
 end else begin
  result:=fDefaultValue;
 end;
end;

procedure TPasLLMStringHashMap<TPasLLMHashMapValue>.SetValue(const aKey:TPasLLMHashMapKey;const aValue:TPasLLMHashMapValue);
begin
 Add(aKey,aValue);
end;

end.
